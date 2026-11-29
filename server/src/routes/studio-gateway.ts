
import {Router, json as parseJson} from 'express';
import {timingSafeEqual, randomUUID} from 'node:crypto';
import {getDb} from '../db/index.js';

const alias = 'studio-auto';
const ordered = ['gemini', 'groq', 'openrouter', 'freellmapi', 'ollama'] as const;
type Provider = typeof ordered[number];
type Route = {provider: Provider; model: string; endpoint: URL; key?: string; inputRate: number; outputRate: number; structured?: boolean; disableReasoning?: boolean; alternate?: Route};
type Message = {role: 'system' | 'user' | 'assistant'; content: string};
type Usage = {prompt_tokens: number; completion_tokens: number; total_tokens: number};
type Result = {content: string; model: string; usage?: Usage};
type Failure = {provider: Provider; model: string; status: number; reason: string};
type Routing = {provider: Provider; model: string; usage?: Usage; failover: Failure[]; time: number};

class UpstreamError extends Error {
  constructor(public status: number, public reason = 'http_error') { super('Upstream request failed'); }
}
const modelName = (value: unknown): value is string => typeof value === 'string' && /^[A-Za-z0-9_.:/-]{1,160}$/.test(value);
const loopback = (url: URL) => ['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname);
const limit = (value: string | undefined, fallback: number, max: number) => {
  const parsed = Number(value ?? fallback);
  if (!Number.isSafeInteger(parsed) || parsed < 0 || parsed > max) throw new Error('Invalid Studio gateway limit.');
  return parsed;
};

function endpoint(raw: string, allowLoopback = false) {
  const url = new URL(raw);
  if (url.username || url.password || url.search || url.hash || url.protocol !== (allowLoopback ? 'http:' : 'https:')
    || (allowLoopback && !loopback(url))) throw new Error('Unapproved Studio gateway endpoint.');
  return url;
}
const suffix = (base: URL, route: string) => new URL(base.href.replace(/\/+$/, '') + '/' + route);
const zero = (value: unknown) => (typeof value === 'string' && /^[+-]?(?:0+(?:\.0*)?|\.0+)(?:e[+-]?\d+)?$/i.test(value)) || value === 0;

export function isFreeOpenRouterModel(model: any): boolean {
  const prices = model?.pricing;
  const inputs = model?.architecture?.input_modalities;
  const outputs = model?.architecture?.output_modalities;
  return modelName(model?.id) && model.id.endsWith(':free') && zero(prices?.prompt) && zero(prices?.completion)
    && (prices.request === undefined || zero(prices.request))
    && (prices.internal_reasoning === undefined || zero(prices.internal_reasoning))
    && (!Array.isArray(inputs) || inputs.includes('text')) && (!Array.isArray(outputs) || outputs.includes('text'));
}

async function payload(response: Response): Promise<any> {
  if (!response.ok) { await response.body?.cancel(); throw new UpstreamError(response.status); }
  const reader = response.body?.getReader();
  const chunks: Uint8Array[] = [];
  let bytes = 0;
  try {
    while (reader) {
      const part = await reader.read();
      if (part.done) break;
      bytes += part.value.byteLength;
      if (bytes > 3_000_000) throw new UpstreamError(502);
      chunks.push(part.value);
    }
    return JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } finally { await reader?.cancel().catch(() => {}); }
}

function tokenUsage(input: unknown, output: unknown): Usage | undefined {
  if (typeof input !== 'number' || typeof output !== 'number' ||
      !Number.isSafeInteger(input) || !Number.isSafeInteger(output) || input < 0 || output < 0 ||
      input > 10_000_000 || output > 10_000_000) return undefined;
  return {prompt_tokens: input, completion_tokens: output, total_tokens: input + output};
}

export function createStudioHostedRouter(env = process.env) {
  const auth = env.STUDIO_GATEWAY_TOKEN;
  if (!auth || auth.length < 32 || /[\r\n]/.test(auth)) throw new Error('STUDIO_GATEWAY_TOKEN required');
  const expected = Buffer.from('Bearer ' + auth);
  const dailyTokens = limit(env.STUDIO_GATEWAY_DAILY_TOKENS, 250_000, 10_000_000);
  const totalMicros = limit(env.STUDIO_GATEWAY_TOTAL_USD_MICROS, 0, 8_000_000);
  const inputRate = limit(env.STUDIO_GEMINI_INPUT_MICROS_PER_1K, 0, 10_000_000);
  const outputRate = limit(env.STUDIO_GEMINI_OUTPUT_MICROS_PER_1K, 0, 10_000_000);
  const attempts = limit(env.STUDIO_GATEWAY_ATTEMPTS, 5, 5);
  const timeout = Math.max(100, limit(env.STUDIO_GATEWAY_ATTEMPT_MS, 25_000, 45_000));
  const router = Router();
  let active = 0;
  let last: Routing | undefined;
  let cache: {until: number; routes: Promise<Route[]>} | undefined;

  async function discover(provider: Provider): Promise<Route | undefined> {
    const signal = AbortSignal.timeout(7000);
    let base: URL;
    let key: string | undefined;
    let selected: string | undefined;
    let data: any;
    if (provider === 'gemini') {
      key = env.GEMINI_API_KEY;
      const approvedModel = env.STUDIO_GEMINI_APPROVED_MODEL;
      if (!key || !modelName(approvedModel) || env.STUDIO_GEMINI_HARD_CAP_VERIFIED !== 'true' ||
        env.STUDIO_GATEWAY_DURABLE_LEDGER !== 'true' || !totalMicros || !inputRate || !outputRate) return;
      base = endpoint('https://generativelanguage.googleapis.com/v1beta');
      const catalog = new URL(suffix(base, 'models'));
      catalog.searchParams.set('pageSize', '100');
      data = await payload(await fetch(catalog, {headers: {'x-goog-api-key': key}, redirect: 'error', signal}));
      if (Array.isArray(data?.models) && data.models.some((m: any) => m.name === 'models/' + approvedModel && m.supportedGenerationMethods?.includes('generateContent'))) selected = approvedModel;
      return selected ? {provider, model: selected, key, endpoint: base, inputRate, outputRate} : undefined;
    }
    if (provider === 'groq') {
      key = env.GROQ_API_KEY;
      if (!key || env.STUDIO_GROQ_FREE_VERIFIED !== 'true') return;
      base = endpoint('https://api.groq.com/openai/v1');
    } else if (provider === 'openrouter') {
      key = env.OPENROUTER_API_KEY;
      if (!key) return;
      base = endpoint('https://openrouter.ai/api/v1');
    } else if (provider === 'freellmapi') {
      key = env.FREELLMAPI_API_KEY;
      if (!key || !env.FREELLMAPI_BASE_URL || env.FREELLMAPI_FREE_ONLY !== 'true') return;
      base = endpoint(env.FREELLMAPI_BASE_URL);
      if (loopback(base) || base.hostname === env.RENDER_EXTERNAL_HOSTNAME || base.hostname === env.STUDIO_GATEWAY_PUBLIC_HOST) return;
    } else {
      if (env.STUDIO_OLLAMA_ENABLED !== 'true') return;
      base = endpoint(env.OLLAMA_BASE_URL || 'http://127.0.0.1:11434/v1', true);
    }
    data = await payload(await fetch(suffix(base, 'models'), {
      headers: key ? {authorization: 'Bearer ' + key} : {}, redirect: 'error', signal,
    }));
    if (!Array.isArray(data?.data)) return;
    const candidates = data.data.filter((model: any) => {
      if (!modelName(model?.id)) return false;
      if (provider === 'openrouter') return isFreeOpenRouterModel(model);
      if (provider === 'groq') return model.active !== false && env.STUDIO_GROQ_FREE_MODELS?.split(',').map(m => m.trim()).includes(model.id);
      if (provider === 'freellmapi') return env.STUDIO_FREELLMAPI_FREE_MODELS?.split(',').map(m => m.trim()).includes(model.id);
      return !/embed|vision|audio/i.test(model.id);
    });
    const preferred = provider === 'openrouter' ? env.STUDIO_OPENROUTER_PREFERRED_MODEL :
      provider === 'ollama' ? env.STUDIO_OLLAMA_PREFERRED_MODEL : undefined;
    const candidate = candidates.find((model: any) => model.id === preferred) ?? candidates[0];
    if (!candidate) return;
    const makeRoute = (entry: {id: string; supported_parameters?: string[]; reasoning?: {mandatory?: boolean; supported_efforts?: string[] | null}}): Route => ({
      provider, model: entry.id, key, endpoint: base, inputRate: 0, outputRate: 0,
      structured: provider !== 'openrouter' || entry.supported_parameters?.includes('response_format') === true,
      disableReasoning: provider === 'openrouter' && entry.reasoning?.mandatory !== true &&
        (entry.reasoning?.supported_efforts === null || entry.reasoning?.supported_efforts?.includes('none') === true),
    });
    const route = makeRoute(candidate);
    const alternate = provider === 'openrouter' ? candidates.find((m: {id: string}) => m.id !== candidate.id) : undefined;
    if (alternate) route.alternate = makeRoute(alternate);
    return route;
  }

  function available() {
    if (cache && cache.until > Date.now()) return cache.routes;
    const routes = Promise.all(ordered.map(provider => discover(provider).catch(() => undefined)))
      .then(values => values.filter((r): r is Route => Boolean(r)));
    cache = {routes, until: Date.now() + 20_000};
    return routes;
  }

  function reserve(tokens: number, micros: number) {
    const db = getDb();
    db.exec('CREATE TABLE IF NOT EXISTS studio_gateway_budget (id INTEGER PRIMARY KEY, day TEXT NOT NULL, daily INTEGER NOT NULL, micros INTEGER NOT NULL)');
    if (tokens > dailyTokens || micros > totalMicros) return false;
    const day = new Date().toISOString().slice(0, 10);
    return db.prepare('INSERT INTO studio_gateway_budget (id,day,daily,micros) VALUES (1,?,?,?) ON CONFLICT(id) DO UPDATE SET day=excluded.day,daily=CASE WHEN day=excluded.day THEN daily+excluded.daily ELSE excluded.daily END,micros=micros+excluded.micros WHERE (day<>excluded.day OR daily+excluded.daily<=?) AND micros+excluded.micros<=?')
      .run(day, tokens, micros, dailyTokens, totalMicros).changes === 1;
  }

  async function complete(route: Route, messages: Message[], output: number, json: boolean, signal: AbortSignal): Promise<Result> {
    const gemini = route.provider === 'gemini';
    const url = suffix(route.endpoint, gemini ? 'models/' + encodeURIComponent(route.model) + ':generateContent' : 'chat/completions');
    const instructed = json ? [{role: 'system', content: 'Return a single valid JSON object. Omit Markdown fences and commentary.'}, ...messages] : messages;
    const text = instructed.map(m => m.role + ': ' + m.content).join('\n');
    const body = gemini ? {contents: [{role: 'user', parts: [{text}]}], generationConfig: {
      maxOutputTokens: output, ...(json ? {responseMimeType: 'application/json'} : {}),
    }} : {model: route.model, messages: instructed, max_tokens: output, stream: false, ...(json && route.structured ? {response_format: {type: 'json_object'}} : {}),
      ...(json && route.disableReasoning ? {reasoning: {effort: 'none'}} : {})};
    const result = await payload(await fetch(url, {method: 'POST', signal, redirect: 'error', headers: {
      'content-type': 'application/json', ...(route.key ? (gemini ? {'x-goog-api-key': route.key} : {authorization: 'Bearer ' + route.key}) : {}),
    }, body: JSON.stringify(body)}));
    let content = gemini ? result?.candidates?.[0]?.content?.parts?.filter((p: any) => !p.thought).map((p: any) => p.text || '').join('') : result?.choices?.[0]?.message?.content;
    if (typeof content !== 'string' || !content.trim()) throw new UpstreamError(502,
      result?.choices?.[0]?.finish_reason === 'length' ? 'incomplete' : 'empty');
    if (json) {
      const trimmed = content.trim();
      const fenced = /^```(?:json)?\s*([\s\S]*?)\s*```$/i.exec(trimmed);
      let parsed: unknown;
      try { parsed = JSON.parse(fenced?.[1] ?? trimmed); } catch { throw new UpstreamError(502, 'invalid_json'); }
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new UpstreamError(502, 'invalid_json');
      content = JSON.stringify(parsed);
    }
    const actual = gemini ? result.modelVersion : result.model;
    const metrics = result?.usageMetadata;
    const usage = gemini ? tokenUsage(metrics?.promptTokenCount,
      (metrics?.candidatesTokenCount ?? 0) + (metrics?.thoughtsTokenCount ?? 0)) :
      tokenUsage(result.usage?.prompt_tokens, result.usage?.completion_tokens);
    return {content, model: modelName(actual) ? actual : route.model, usage};
  }

  router.use((req, res, next) => {
    res.set('Cache-Control', 'no-store');
    if (req.method === 'GET' && req.path === '/api/ping') { res.json({ok: true}); return; }
    if (!((req.method === 'GET' && req.path === '/v1/models') ||
          (req.method === 'POST' && req.path === '/v1/chat/completions'))) { res.sendStatus(404); return; }
    const actual = Buffer.from(req.headers.authorization || '');
    if (actual.length !== expected.length || !timingSafeEqual(actual, expected)) { res.sendStatus(401); return; }
    next();
  });
  router.get('/v1/models', async (_req, res) => {
    const routes = await available();
    res.json({object: 'list', data: routes.length ? [{id: alias, object: 'model', owned_by: 'studio'}] : [],
      studio: {providers: ordered.map(provider => {
        const route = routes.find(r => r.provider === provider);
        return {provider, model: route?.model, available: Boolean(route)};
      }), last, storage: env.STUDIO_GATEWAY_DURABLE_LEDGER === 'true' ? 'configured-persistent' : 'ephemeral'}});
  });
  router.post('/v1/chat/completions', requireJson, async (req, res) => {
    const {model, messages, max_tokens, stream, response_format, tools, n} = req.body || {};
    const output = max_tokens ?? 2048;
    const schema = response_format?.type === 'json_schema' ? response_format.json_schema : undefined;
    const validSchema = schema !== null && typeof schema === 'object' && !Array.isArray(schema) &&
      typeof schema.schema === 'object' && schema.schema !== null && !Array.isArray(schema.schema) &&
      Buffer.byteLength(JSON.stringify(schema.schema), 'utf8') <= 8000;
    const json = response_format?.type === 'json_object' || validSchema;
    if (model !== alias || stream === true || tools !== undefined || (n !== undefined && n !== 1) ||
        (response_format && !json && response_format.type !== 'text') || !Number.isSafeInteger(output) || output < 1 || output > 8192 ||
        !Array.isArray(messages) || !messages.length || messages.length > 30 ||
        !messages.every(m => m && ['system', 'user', 'assistant'].includes(m.role) && typeof m.content === 'string' && m.content.trim())) {
      res.status(400).json({error: {message: 'Only bounded Studio text requests are supported.'}}); return;
    }
    const prompted: Message[] = validSchema ? [{role: 'system', content: 'Follow this JSON response schema: ' + JSON.stringify(schema.schema)}, ...messages] : messages;
    const input = Buffer.byteLength(JSON.stringify(prompted), 'utf8') + 512;
    if (input > 64_000) { res.sendStatus(413); return; }
    if (active >= 3) { res.sendStatus(429); return; }
    active++;
    const controller = new AbortController();
    const disconnect = () => controller.abort();
    res.once('close', disconnect);
    try {
      const routes = await available();
      const failover: Failure[] = [];
      let attempted = false;
      const alternate = routes.find(route => route.alternate)?.alternate;
      const candidates = alternate ? [...routes, alternate] : routes;
      for (const route of candidates.slice(0, attempts)) {
        if (controller.signal.aborted) return;
        const micros = Math.ceil((input * route.inputRate + output * route.outputRate) / 1000);
        if (!reserve(input + output, micros)) { failover.push({provider: route.provider, model: route.model, status: 429, reason: 'budget'}); continue; }
        attempted = true;
        try {
          const result = await complete(route, prompted, output, json, AbortSignal.any([controller.signal, AbortSignal.timeout(timeout)]));
          if (controller.signal.aborted) return;
          last = {provider: route.provider, model: result.model, usage: result.usage, failover, time: Date.now()};
          res.json({id: 'studio-' + randomUUID(), object: 'chat.completion', created: Math.floor(Date.now() / 1000), model: result.model,
            choices: [{index: 0, message: {role: 'assistant', content: result.content}, finish_reason: 'stop'}], usage: result.usage, studio: last});
          return;
        } catch (error) {
          if (controller.signal.aborted) return;
          const failure = error instanceof UpstreamError ? error : error instanceof Error && error.name === 'TimeoutError'
            ? new UpstreamError(504, 'timeout') : new UpstreamError(502, 'invalid_response');
          failover.push({provider: route.provider, model: route.model, status: failure.status, reason: failure.reason});
        }
      }
      res.status(!attempted && failover.length ? 429 : 503).json({error: {message: 'No approved Studio provider completed the request.'}, studio: {failover}});
    } catch {
      if (!controller.signal.aborted && !res.headersSent) res.status(503).json({error: {message: 'Studio gateway could not reserve or route the request.'}});
    } finally { active--; res.off('close', disconnect); }
  });
  router.use((_req, res) => { res.sendStatus(404); });
  return router;
}

const requireJson = parseJson({limit: '70kb', strict: true});
