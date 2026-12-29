import { defineCollection } from 'astro:content';
import { z } from 'astro/zod';
import { glob } from 'astro/loaders';
export const collections = {
  chapters: defineCollection({ loader: glob({ pattern: '*.md', base: './src/content/chapters' }), schema: z.object({ n: z.number(), title: z.string(), blurb: z.string(), part: z.string(), weeks: z.string(), pdf: z.array(z.string()).default([]), exam: z.array(z.string()).default([]) }) }),
  exam: defineCollection({ loader: glob({ pattern: '*.md', base: './src/content/exam' }), schema: z.object({ order: z.number(), title: z.string(), group: z.string(), chapter: z.number().optional() }) }),
};
