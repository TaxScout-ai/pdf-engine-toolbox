// TAX-14396: the smoke test of a prod engine deploy. Runs inside the Inngest
// worker's container (docker exec … node --input-type=module -), so it reaches the engine
// exactly as document masking does, with the worker's own PDF_ENGINE_URL and
// PDF_ENGINE_SECRET; it prints neither. Passes when /health serves the expected
// build and a fictional W-2 (tests/golden "w2_text", SSN ending 5678, EIN ending
// 4567) comes back masked. Exit 0 = pass.
import crypto from 'node:crypto';

const W2 = '@W2_B64@';
const expect = process.env.EXPECT ?? '';
const base = (process.env.PDF_ENGINE_URL ?? '').replace(/\/$/, '');
const secret = process.env.PDF_ENGINE_SECRET ?? '';
if (!base || !secret || !/^[0-9a-f]{40}$/.test(expect)) {
  console.log('SMOKE setup: the worker container has no engine URL or secret, or no build was named');
  process.exit(1);
}
const deadline = Date.now() + Number(process.env.HEALTH_WAIT_S ?? 300) * 1000;
let seen = {};
for (;;) {
  try {
    const r = await fetch(`${base}/health`, { signal: AbortSignal.timeout(10_000) });
    seen = r.ok ? await r.json() : { http: r.status };
    if (r.ok && seen.build_commit === expect) break;
  } catch (e) {
    seen = { error: e.name };
  }
  if (Date.now() > deadline) {
    console.log(`SMOKE health: FAILED, ${expect.slice(0, 7)} never served (last: ${
      seen.build_commit ? `build ${String(seen.build_commit).slice(0, 7)}` : seen.http ? `HTTP ${seen.http}` : seen.error})`);
    process.exit(1);
  }
  await new Promise((r) => setTimeout(r, 5_000));
}
console.log(`SMOKE health: ok, serving ${expect.slice(0, 7)}`);

// A unique tail after %%EOF: the engine caches by content hash, and a cached
// answer would pass a broken engine.
const pdf = Buffer.concat([Buffer.from(W2, 'base64'), Buffer.from(`\n%smoke ${Date.now()}\n`)]);
const body = JSON.stringify({ content_base64: pdf.toString('base64'), media_type: 'application/pdf', text_layer_only: true });
const path = '/redact/identifiers';
const ts = String(Date.now());
const hash = crypto.createHash('sha256').update(body).digest('hex');
const sig = crypto.createHmac('sha256', secret).update(`${ts}:POST:${path}:${hash}`).digest('hex');
let status = 0;
let got = [];
let json = null;
try {
  const r = await fetch(`${base}${path}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'X-Timestamp': ts, 'X-Signature': sig },
    body,
    signal: AbortSignal.timeout(60_000),
  });
  status = r.status;
  json = await r.json().catch(() => null);
  got = (json?.data?.redactions ?? []).map((x) => `${x.kind}:${x.last4}`).sort();
} catch (e) {
  status = e.name;
}
const ok = status === 200 && json?.success === true && Boolean(json?.data?.pdf_base64)
  && got.includes('ssn:5678') && got.includes('ein:4567');
console.log(`SMOKE redact: ${ok ? 'ok' : 'FAILED'}, HTTP ${status}, masked [${got.join(', ')}]`);
process.exit(ok ? 0 : 1);
