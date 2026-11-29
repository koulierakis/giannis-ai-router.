
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';
import express from 'express';
import {once} from 'node:events';
import type {AddressInfo} from 'node:net';
import {randomBytes} from 'node:crypto';
import {connectDb, getDb} from '../../db/index.js';
import {createStudioHostedRouter, isFreeOpenRouterModel} from '../../routes/studio-gateway.js';

const studioToken = randomBytes(32).toString('hex');
const realFetch = globalThis.fetch;
const free = {id: 'vendor/free:free', pricing: {prompt: '0', completion: '0'}};
const settings = {STUDIO_GATEWAY_TOKEN: studioToken, GROQ_API_KEY: 'groq-fixture',
  STUDIO_GROQ_FREE_VERIFIED: 'true', STUDIO_GROQ_FREE_MODELS: 'fixture-groq', OPENROUTER_API_KEY: 'openrouter-fixture'};
beforeEach(() => { connectDb(':memory:'); });
afterEach(() => { vi.unstubAllGlobals(); getDb().close(); });

async function withServer(env: NodeJS.ProcessEnv, use: (url: string) => Promise<void>) {
  const app = express();
  app.use(createStudioHostedRouter(env));
  const server = app.listen(0, '127.0.0.1');
  await once(server, 'listening');
  try { await use('http://127.0.0.1:' + (server.address() as AddressInfo).port); }
  finally { server.closeAllConnections(); await new Promise<void>(resolve => server.close(() => resolve())); }
}
const headers = {authorization: 'Bearer ' + studioToken,'content-type': 'application/json'};
const request = {model: 'studio-auto', messages: [{role: 'user', content: 'Now respond'}], max_tokens: 20};

describe('hosted Studio gateway', () => {
  it('accepts only verified zero-cost OpenRouter IDs', () => {
    expect(isFreeOpenRouterModel(free)).toBe(true);
    expect(isFreeOpenRouterModel({...free, id: 'vendor/paid'})).toBe(false);
    expect(isFreeOpenRouterModel({...free, pricing: {prompt:'0',completion:'0',request:'0.1'}})).toBe(false);
    expect(isFreeOpenRouterModel({...free, pricing: {prompt:'0',completion:''}})).toBe(false);
  });
  it('keeps dashboard private even with the right bearer and never starts inference for unauthenticated traffic', async () => {
    const calls = vi.fn();
    vi.stubGlobal('fetch', calls);
    await withServer(settings, async url => {
      expect((await realFetch(url + '/')).status).toBe(404);
      expect((await realFetch(url + '/api/keys', {headers})).status).toBe(404);
      expect((await realFetch(url + '/v1/models')).status).toBe(401);
      expect((await realFetch(url + '/v1/chat/completions', {method:'POST', body: JSON.stringify(request)})).status).toBe(401);
    });
    expect(calls).toHaveBeenCalledTimes(0);
  });
  for (const first of [401,403,404,429,500,502,504]) {
    it('fails over from Groq HTTP ' + first + ' to a discovered zero-cost model', async () => {
      const calls: string[] = [];
      vi.stubGlobal('fetch', async (address: URL, args: RequestInit) => {
        const url = new URL(address);
        const groq = url.hostname === 'api.groq.com';
        if (args.method !== 'POST') return Response.json({data: groq ? [{id:'fixture-groq',active:true}] : [free]});
        calls.push(url.hostname);
        if (groq) return new Response('sensitive fixture body', {status:first});
        const sent = JSON.parse(String(args.body));
        expect(sent.model).toBe(free.id);
        return Response.json({model: free.id, choices:[{message:{content:'Working fixture'}}],
          usage:{prompt_tokens:10,completion_tokens:2}});
      });
      await withServer(settings, async url => {
        const models = await realFetch(url + '/v1/models', {headers});
        expect((await models.json()).data[0].id).toBe('studio-auto');
        const value = await realFetch(url + '/v1/chat/completions', {method:'POST',headers,body:JSON.stringify(request)});
        expect(value.status).toBe(200);
        const response = await value.json();
        expect(response.studio).toMatchObject({provider:'openrouter',model:free.id,usage:{total_tokens:12},failover:[{provider:'groq',status:first}]});
        expect(JSON.stringify(response)).not.toContain('sensitive fixture body');
      });
      expect(calls).toEqual(['api.groq.com','openrouter.ai']);
    });
  }

  it('continues after a real abort-signal timeout and normalizes a fenced JSON object', async () => {
    vi.stubGlobal('fetch', async (address: URL, args: RequestInit) => {
      const groq = new URL(address).hostname === 'api.groq.com';
      if (args.method !== 'POST') return Response.json({data: groq ? [{id:'fixture-groq'}] : [free]});
      if (groq) await new Promise((_, reject) => {
        args.signal?.addEventListener('abort', () => reject(args.signal?.reason), {once: true});
      });
      return Response.json({model: free.id, choices: [{message: {content: '\x60\x60\x60json\n{"result":"ok"}\n\x60\x60\x60'}}]});
    });
    await withServer({...settings, STUDIO_GATEWAY_ATTEMPT_MS:'100'}, async url => {
      const reply = await realFetch(url + '/v1/chat/completions', {
        method:'POST', headers, body: JSON.stringify({...request, response_format:{type:'json_object'}}),
      });
      expect(reply.status).toBe(200);
      const response = await reply.json();
      expect(response.studio.failover).toEqual([{provider:'groq',model:'fixture-groq',status:504,reason:'timeout'}]);
      expect(JSON.parse(response.choices[0].message.content)).toEqual({result:'ok'});
    });
  });
  it('continues after a malformed structured response', async () => {
    vi.stubGlobal('fetch', async (address: URL, args: RequestInit) => {
      const groq = new URL(address).hostname === 'api.groq.com';
      if (args.method !== 'POST') return Response.json({data: groq ? [{id:'fixture-groq'}] : [free]});
      return Response.json({choices: [{message: {content: groq ? '[]' : '{"result":true}'}}]});
    });
    await withServer(settings, async url => {
      const reply = await realFetch(url + '/v1/chat/completions', {
        method:'POST', headers, body: JSON.stringify({...request, response_format:{type:'json_object'}}),
      });
      expect(reply.status).toBe(200);
      expect((await reply.json()).studio.failover).toEqual([{provider:'groq',model:'fixture-groq',status:502,reason:'invalid_json'}]);
    });
  });

  it('aborts the active provider when the caller cancels and skips subsequent providers', async () => {
    let start!: () => void;
    let stop!: () => void;
    const started = new Promise<void>(resolve => { start = resolve; });
    const stopped = new Promise<void>(resolve => { stop = resolve; });
    const requests: string[] = [];
    vi.stubGlobal('fetch', async (address: URL, args: RequestInit) => {
      const host = new URL(address).hostname;
      if (args.method !== 'POST') return Response.json({data: host === 'api.groq.com' ? [{id:'fixture-groq'}] : [free]});
      requests.push(host);
      await new Promise((_, reject) => {
        args.signal?.addEventListener('abort', () => { stop(); reject(args.signal?.reason); }, {once: true});
        start();
      });
      throw new Error('Unreachable');
    });
    await withServer(settings, async url => {
      const controller = new AbortController();
      const pending = realFetch(url + '/v1/chat/completions', {
        method:'POST', headers, signal: controller.signal, body: JSON.stringify(request),
      });
      await started;
      controller.abort();
      await expect(pending).rejects.toMatchObject({name:'AbortError'});
      await stopped;
      expect(requests).toEqual(['api.groq.com']);
    });
  });

  it('rejects paid-provider activation without verification and stops before inference when the budget is depleted', async () => {
    const fetcher = vi.fn(async () => Response.json({data:[free]}));
    vi.stubGlobal('fetch', fetcher);
    await withServer({...settings, STUDIO_GROQ_FREE_VERIFIED:'false', GEMINI_API_KEY:'gemini-fixture', STUDIO_GATEWAY_DAILY_TOKENS:'1'}, async url => {
      const res = await realFetch(url + '/v1/chat/completions', {method:'POST',headers,body:JSON.stringify(request)});
      expect(res.status).toBe(429);
    });
    expect(fetcher).toHaveBeenCalledTimes(1);
  });
});
