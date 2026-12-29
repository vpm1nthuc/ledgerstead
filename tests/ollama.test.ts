import { after, describe, it } from 'node:test';
import assert from 'node:assert';
import type { AddressInfo } from 'node:net';
import { app } from '../server';
import { buildSampleWorkspace } from '../src/data/sampleWorkspace';
import { runAssistant } from '../src/server/assistant';
import { createOllama, isCloudModel, toOllamaMessages } from '../src/server/ollama';
import { askAssistant } from '../src/services/assistantClient';

const sample = buildSampleWorkspace(new Date(2026, 11, 24));
const context = { entries: sample.bookEntries, profile: sample.profile! };

/** Ollama giả: trả lần lượt các câu trả lời và giữ lại yêu cầu đã nhận. */
function fakeOllama(replies: Array<{ message?: any; prompt_eval_count?: number; done_reason?: string; error?: string; status?: number }>) {
  const requests: any[] = [];
  const send = (async (url: URL, init: any) => {
    requests.push({ url: String(url), body: JSON.parse(init.body) });
    const { status = 200, message, ...last } = replies.shift()!;
    if (last.error) return new Response(JSON.stringify(last), { status });
    // Gửi từng ký tự một dòng và cắt giữa byte, như luồng thật có thể bị cắt ở bất kỳ đâu.
    const lines = [...[...message.content].map((c) => ({ message: { content: c }, done: false })), { message: { ...message, content: '' }, ...last, done: true }];
    const bytes = new TextEncoder().encode(lines.map((l) => JSON.stringify(l) + '\n').join(''));
    return new Response(new ReadableStream({ start(c) { for (let i = 0; i < bytes.length; i += 7) c.enqueue(bytes.slice(i, i + 7)); c.close(); } }));
  }) as unknown as typeof fetch;
  return { requests, ai: createOllama({ fetch: send }) };
}
const call = (name: string, args: object) => ({ message: { role: 'assistant', content: '', tool_calls: [{ function: { name, arguments: args } }] }, prompt_eval_count: 900 });
const say = (content: string) => ({ message: { role: 'assistant', content }, prompt_eval_count: 900 });
const ask = (ai: any, question: string) =>
  askAssistant(question, [], context, '2026-12-24', (body: any) => runAssistant({ ai, model: 'qwen3.5:4b', maxAttempts: 1, ...body }));

describe('Trợ lý chạy bằng Ollama', () => {
  it('đi hết vòng công cụ và vẫn lọc nguồn như với Gemini', async () => {
    const { ai, requests } = fakeOllama([
      call('search_regulations', { query: 'lưu trữ sổ sách' }),
      call('get_ledger_summary', { from: '2026-01-01', to: '2026-12-31' }),
      say('Lưu tối thiểu 5 năm [tt152-d3-k2] [bia-dat-1].'),
    ]);
    const { answer } = await ask(ai, 'Sổ phải giữ bao lâu?');
    assert.strictEqual(answer.text, 'Lưu tối thiểu 5 năm [1].');
    assert.deepStrictEqual(answer.citations.map((c) => c.id), ['tt152-d3-k2']);
    assert.deepStrictEqual(answer.toolsUsed, ['get_ledger_summary']);

    const last = requests.at(-1).body;
    assert.deepStrictEqual(last.messages.map((m: any) => m.role), ['system', 'user', 'assistant', 'tool', 'assistant', 'tool']);
    assert.strictEqual(last.messages[3].tool_name, 'search_regulations');
    assert.ok(last.messages[3].content.endsWith('ví dụ [tt152-d3-k2].') && !last.messages[5].content.includes('ngoặc vuông'));
    assert.strictEqual(last.tools[0].function.parameters.type, 'object');
    assert.strictEqual(last.options.num_ctx, 8192);
    assert.ok(requests.every((r) => r.url === 'http://127.0.0.1:11434/api/chat'));
  });

  it('bản nháp vẫn phải qua người dùng', async () => {
    const { ai } = fakeOllama([call('draft_entry', { transactionDate: '2026-12-23', description: 'Bán bánh', transactionType: 'Doanh thu', amount: 2_000_000 }), say('Đã soạn nháp.')]);
    const { answer } = await ask(ai, 'Ghi giúp tôi 2 triệu tiền bánh');
    assert.strictEqual(answer.drafts[0].amount, 2_000_000);
  });

  it('báo lỗi khi ngữ cảnh đầy thay vì trả lời thiếu', async () => {
    const { ai } = fakeOllama([{ ...say('...'), prompt_eval_count: 8192 }]);
    await assert.rejects(ask(ai, 'Câu hỏi'), /dài hơn ngữ cảnh/);
  });

  it('không coi câu trả lời bị cắt là câu trả lời', async () => {
    const { ai } = fakeOllama([{ ...say('lặp lặp lặp'), done_reason: 'length' }]);
    await assert.rejects(ask(ai, 'Câu hỏi'), /bị cắt/);
  });

  it('chuyển nguyên lỗi của Ollama, ví dụ chưa tải model', async () => {
    const { ai } = fakeOllama([{ error: "model 'x' not found", status: 404 }]);
    await assert.rejects(ask(ai, 'Câu hỏi'), (e: any) => e.status === 404 && /not found/.test(e.message));
  });

  it('không bao giờ gọi model trên máy chủ của Ollama', async () => {
    assert.ok(isCloudModel('glm-5.4:cloud') && isCloudModel('gpt-oss:120b-cloud') && !isCloudModel('qwen3.5:4b'));
    const { ai, requests } = fakeOllama([say('...')]);
    await assert.rejects(runAssistant({ ai, model: 'glm-5.4:cloud', maxAttempts: 1, contents: [{ role: 'user', parts: [{ text: 'a' }] }], today: '2026-12-24' }));
    assert.strictEqual(requests.length, 0);
  });

  it('không gửi phần suy luận của mô hình', () => {
    assert.deepStrictEqual(toOllamaMessages([{ role: 'model', parts: [{ text: 'nghĩ', thought: true }, { text: 'đáp' }] }]), [{ role: 'assistant', content: 'đáp' }]);
  });
});

describe('Máy chủ ở chế độ model tại chỗ', () => {
  const saved = { ...process.env };
  const server = app.listen(0);
  const health = async () => (await fetch(`http://127.0.0.1:${(server.address() as AddressInfo).port}/api/health`)).json();
  after(() => {
    server.close();
    process.env = saved;
  });

  it('trợ lý chỉ bật khi có model chạy tại chỗ, kể cả khi còn khóa Gemini', async () => {
    Object.assign(process.env, { AI_PROVIDER: 'ollama', GEMINI_API_KEY: 'khoa-thu', OLLAMA_MODEL: '' });
    assert.strictEqual((await health()).ai, 'off');
    process.env.OLLAMA_MODEL = 'glm-5.4:cloud';
    assert.strictEqual((await health()).ai, 'off');
    process.env.OLLAMA_MODEL = 'qwen3.5:4b';
    const on = await health();
    assert.strictEqual(on.ai, 'login');
    assert.strictEqual(on.aiLocal, true);
  });
});
