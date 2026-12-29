import type { Content, GenerateContentResponse, GoogleGenAI, Part } from '@google/genai';
import { toJsonSchema } from './toolDefinitions';

export interface OllamaOptions {
  /** Mặc định chỉ nói chuyện với Ollama trên chính máy này. */
  url?: string;
  /** Số token ngữ cảnh. Không đặt thì Ollama dùng 4k trên máy không có GPU rời và cắt mất đầu hội thoại. */
  contextTokens?: number;
  fetch?: typeof fetch;
}

interface OllamaMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
  tool_name?: string;
  tool_calls?: Array<{ function: { name: string; arguments: Record<string, unknown> } }>;
}

export const DEFAULT_CONTEXT_TOKENS = 8192;
/** Model nhỏ đôi khi lặp mãi một đoạn; câu trả lời bình thường ngắn hơn mức này nhiều. */
const MAX_ANSWER_TOKENS = 1500;

/** Ollama cũng chạy được model trên máy chủ của họ. Chế độ này hứa dữ liệu không rời máy nên phải chặn. */
export const isCloudModel = (model: string) => /[:-]cloud$/i.test(model.trim());

/** Đổi hội thoại kiểu Gemini sang kiểu Ollama. */
export function toOllamaMessages(contents: Content[], system?: string): OllamaMessage[] {
  const messages: OllamaMessage[] = system ? [{ role: 'system', content: system }] : [];
  for (const { role, parts = [] } of contents) {
    const text = parts.filter((p) => p.text && !p.thought).map((p) => p.text).join('');
    const calls = parts.flatMap((p) => (p.functionCall ? [p.functionCall] : []));
    if (role === 'model') {
      messages.push({
        role: 'assistant',
        content: text,
        ...(calls.length && { tool_calls: calls.map((c) => ({ function: { name: c.name || '', arguments: c.args || {} } })) }),
      });
      continue;
    }
    for (const p of parts) {
      const result = p.functionResponse;
      if (!result) continue;
      // Model nhỏ hay quên quy tắc dẫn nguồn ở đầu hội thoại, nên nhắc lại ngay cạnh các đoạn quy định.
      const firstId = (result.response as any)?.passages?.[0]?.id;
      const reminder = firstId ? `\n\nKhi trả lời, sau mỗi ý phải ghi mã đoạn (id) đã dùng trong ngoặc vuông, ví dụ [${firstId}].` : '';
      messages.push({ role: 'tool', tool_name: result.name, content: JSON.stringify(result.response ?? {}) + reminder });
    }
    if (text) messages.push({ role: 'user', content: text });
  }
  return messages;
}

/** Gộp các mẩu trả lời. Phải đọc theo luồng vì fetch của Node tự ngắt khi chờ phản hồi quá 5 phút. */
async function readStream(response: Response) {
  const total = { content: '', toolCalls: [] as any[], inputTokens: 0, outputTokens: 0, doneReason: '', isDone: false };
  const decoder = new TextDecoder();
  let rest = '';
  const take = (line: string) => {
    if (!line.trim()) return;
    const chunk = JSON.parse(line);
    if (chunk.error) throw new Error(`Ollama: ${chunk.error}`);
    total.content += chunk.message?.content ?? '';
    total.toolCalls.push(...(chunk.message?.tool_calls ?? []));
    if (chunk.done) Object.assign(total, { inputTokens: chunk.prompt_eval_count ?? 0, outputTokens: chunk.eval_count ?? 0, doneReason: chunk.done_reason ?? '', isDone: true });
  };
  for await (const bytes of response.body as unknown as AsyncIterable<Uint8Array>) {
    const lines = (rest + decoder.decode(bytes, { stream: true })).split('\n');
    rest = lines.pop()!;
    lines.forEach(take);
  }
  take(rest);
  if (!total.isDone) throw new Error('Ollama ngắt giữa chừng.');
  return total;
}

/** Bọc Ollama bằng đúng phần giao diện của GoogleGenAI mà trợ lý dùng, để vòng lặp công cụ chỉ có một bản. */
export function createOllama({ url = 'http://127.0.0.1:11434', contextTokens = DEFAULT_CONTEXT_TOKENS, fetch: send = fetch }: OllamaOptions = {}): Pick<GoogleGenAI, 'models'> {
  const generateContent = async ({ model, contents, config }: any): Promise<GenerateContentResponse> => {
    if (isCloudModel(model)) throw new Error('Model này chạy trên máy chủ của Ollama, không phải trên máy bạn.');
    const declarations = config?.tools?.[0]?.functionDeclarations ?? [];
    const response = await send(new URL('/api/chat', url), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: config?.abortSignal,
      body: JSON.stringify({
        model,
        stream: true,
        think: false,
        keep_alive: '30m',
        messages: toOllamaMessages(contents, config?.systemInstruction),
        tools: declarations.map((d: any) => ({ type: 'function', function: { ...d, parameters: toJsonSchema(d.parameters) } })),
        options: { num_ctx: contextTokens, num_predict: MAX_ANSWER_TOKENS, temperature: 0 },
      }),
    });
    if (!response.ok) {
      const { error } = (await response.json().catch(() => null)) ?? {};
      throw Object.assign(new Error(`Ollama: ${error || `HTTP ${response.status}`}`), { status: response.status });
    }
    const reply = await readStream(response);
    // Thà báo lỗi còn hơn trả lời thiếu hướng dẫn hoặc thiếu điều luật vì ngữ cảnh đã bị cắt.
    if (reply.inputTokens + reply.outputTokens >= contextTokens) {
      throw new Error('Hội thoại dài hơn ngữ cảnh của model. Hãy bắt đầu cuộc trò chuyện mới.');
    }
    if (reply.doneReason === 'length') throw new Error('Model trả lời quá dài và bị cắt.');
    const parts: Part[] = [
      ...(reply.content ? [{ text: reply.content }] : []),
      ...reply.toolCalls.map((c: any) => ({ functionCall: { name: c.function?.name, args: c.function?.arguments ?? {} } })),
    ];
    return {
      candidates: [{ content: { role: 'model', parts } }],
      usageMetadata: { promptTokenCount: reply.inputTokens, candidatesTokenCount: reply.outputTokens },
    } as GenerateContentResponse;
  };
  return { models: { generateContent } } as unknown as Pick<GoogleGenAI, 'models'>;
}
