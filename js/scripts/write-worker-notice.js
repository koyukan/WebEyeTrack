#!/usr/bin/env node

/**
 * Write dist/webeyetrack.worker.js.LICENSE.txt, the notice the worker's first
 * line points to: WebEyeTrack's own license, the license of every npm package
 * the worker bundles (read from its source map), and the comments webpack
 * extracted from the bundle.
 *
 * Runs right after the worker build, which writes the extracted comments to
 * that same file. With --check, verifies an existing notice instead: every
 * license section must be there in full, and the extracted comments nonempty.
 *
 * A bundled package without a license file of its own needs licenses/<name>.txt,
 * unless it is Apache-2.0, whose full text is appended once.
 */

const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const WORKER = path.join(ROOT, 'dist/webeyetrack.worker.js');
const NOTICE = `${WORKER}.LICENSE.txt`;
const HEADER = 'webeyetrack.worker.js bundles WebEyeTrack and the npm packages listed below.';
const APACHE = 'Apache-2.0';

const read = (file) => fs.readFileSync(file, 'utf8').replace(/\r\n?/g, '\n').trim();
const ownPackage = JSON.parse(read(path.join(ROOT, 'package.json')));
const ownLicense = read(path.join(ROOT, 'LICENSE'));
const PRESERVED = 'Notices preserved from the bundled source';

function bundledPackages() {
  const { sources } = JSON.parse(read(`${WORKER}.map`));
  const nested = sources.find((source) => source.split('node_modules/').length > 2);
  if (nested) {
    // Its license and version would be read from the hoisted copy, or not at all.
    throw new Error(`The worker bundles a nested package, which this script doesn't handle: ${nested}`);
  }
  return [...new Set(sources
    .map((source) => source.match(/node_modules\/((?:@[^/]+\/)?[^/]+)/)?.[1])
    .filter(Boolean))].sort();
}

function section(heading, details, text) {
  return ['='.repeat(80), heading, ...details, '-'.repeat(80), text, ''].join('\n');
}

/**
 * The notice's license sections as [name, text] pairs: WebEyeTrack's own and
 * one per bundled package, plus the Apache-2.0 text when a package needs it.
 */
function licenseSections() {
  const sections = [[ownPackage.name, section(`${ownPackage.name} ${ownPackage.version}`, [`License: ${ownPackage.license}`], ownLicense)]];
  let needsApacheText = false;
  for (const name of bundledPackages()) {
    const dir = path.join(ROOT, 'node_modules', name);
    const meta = JSON.parse(read(path.join(dir, 'package.json')));
    const ownFile = fs.readdirSync(dir).find((file) => /^licen[cs]e(\.(md|txt))?$/i.test(file));
    const vendored = path.join(ROOT, 'licenses', `${name}.txt`);
    let text;
    if (ownFile) {
      text = read(path.join(dir, ownFile));
    } else if (fs.existsSync(vendored)) {
      text = read(vendored);
    } else if (meta.license === APACHE) {
      text = 'Licensed under the Apache License, Version 2.0, reproduced at the end of this file.';
    } else {
      throw new Error(`${name} (${meta.license}) ships no license file: add licenses/${name}.txt`);
    }
    needsApacheText ||= !ownFile && meta.license.includes(APACHE);
    const url = meta.homepage || meta.repository?.url || (typeof meta.repository === 'string' ? meta.repository : null);
    sections.push([name, section(`${name} ${meta.version}`, [`License: ${meta.license}`, ...(url ? [url] : [])], text)]);
  }
  const apache = needsApacheText
    ? [APACHE, section('Apache License 2.0', ['https://www.apache.org/licenses/LICENSE-2.0'], read(path.join(ROOT, 'licenses', `${APACHE}.txt`)))]
    : null;
  return { sections, apache };
}

function write() {
  const extracted = read(NOTICE);
  if (extracted.startsWith(HEADER)) {
    throw new Error(`${path.relative(ROOT, NOTICE)} is already a full notice; rebuild the worker first`);
  }
  const { sections, apache } = licenseSections();
  const parts = [...sections.map(([, text]) => text), section(PRESERVED, [], extracted), ...(apache ? [apache[1]] : [])];
  fs.writeFileSync(NOTICE, `${HEADER}\n\n${parts.join('\n')}`);
  console.log(`Wrote ${path.relative(ROOT, NOTICE)} covering ${sections.length - 1} bundled packages`);
}

/** Sections the notice lacks, compared in full, text included. */
function missingSections() {
  const notice = fs.readFileSync(NOTICE, 'utf8');
  const { sections, apache } = licenseSections();
  const missing = [...sections, ...(apache ? [apache] : [])]
    .filter(([, text]) => !notice.includes(text))
    .map(([name]) => name);
  // The comments webpack extracted can't be rebuilt here; they must be present and nonempty.
  if (!new RegExp(`^${PRESERVED}\\n-{80}\\n\\S`, 'm').test(notice)) missing.push(PRESERVED.toLowerCase());
  return missing;
}

try {
  if (process.argv.includes('--check')) {
    const missing = missingSections();
    if (missing.length > 0) {
      console.error(`${path.relative(ROOT, NOTICE)} is missing the license text for: ${missing.join(', ')}`);
      process.exit(1);
    }
  } else {
    write();
  }
} catch (error) {
  console.error(error.message);
  process.exit(1);
}
