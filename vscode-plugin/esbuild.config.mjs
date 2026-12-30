import esbuild from 'esbuild';

const prod = process.argv.includes('--production') || !process.argv.includes('--watch');

const context = await esbuild.context({
  entryPoints: ['src/extension.ts'],
  bundle: true,
  external: ['vscode'],
  format: 'cjs',
  platform: 'node',
  target: 'es2020',
  logLevel: 'info',
  sourcemap: prod ? false : 'inline',
  treeShaking: true,
  outfile: 'dist/extension.js',
});

if (prod) {
  await context.rebuild();
  await context.dispose();
} else {
  await context.watch();
}
