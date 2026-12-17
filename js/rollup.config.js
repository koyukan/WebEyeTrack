import typescript from '@rollup/plugin-typescript';
import resolve from '@rollup/plugin-node-resolve';
import commonjs from '@rollup/plugin-commonjs';
import terser from '@rollup/plugin-terser';
import dts from 'rollup-plugin-dts';

// Only the worker bundles these. Kept external here so an accidental import
// in the package root stays visible, and validate-build.sh fails on it.
const external = [
  '@mediapipe/tasks-vision',
  '@tensorflow/tfjs',
  'ml-matrix'
];

const library = (input, file, format, tsconfig, minify = false) => ({
  input,
  output: {
    file,
    format,
    sourcemap: true,
    exports: 'named'
  },
  external,
  plugins: [
    resolve({
      browser: true,
      preferBuiltins: false
    }),
    commonjs(),
    typescript({
      tsconfig,
      declaration: false
    }),
    ...(minify ? [terser()] : [])
  ]
});

const types = (input, file) => ({
  input,
  output: {
    file,
    format: 'esm'
  },
  plugins: [dts()]
});

export default [
  library('src/index.ts', 'dist/index.esm.js', 'esm', './tsconfig.esm.json'),
  library('src/index.ts', 'dist/index.esm.min.js', 'esm', './tsconfig.esm.json', true),
  library('src/index.ts', 'dist/index.cjs', 'cjs', './tsconfig.cjs.json'),
  types('dist/types/index.d.ts', 'dist/index.d.ts')
];
