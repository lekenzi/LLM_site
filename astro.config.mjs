import { defineConfig } from 'astro/config';
import { unified } from '@astrojs/markdown-remark';
import { remarkPlugins, rehypePlugins } from './src/lib/md-plugins.mjs';
export default defineConfig({
  site: 'https://lekenzi.github.io',
  base: '/LLM_site',
  trailingSlash: 'always',
  markdown: { processor: unified({ remarkPlugins, rehypePlugins, smartypants: false }), syntaxHighlight: 'shiki', shikiConfig: { themes: { light: 'github-light', dark: 'github-dark' } } },
});
