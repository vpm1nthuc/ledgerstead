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
      if (p.functionResponse) messages.push({ role: 'tool', tool_name: p.functionResponse.name, content: JSON.stringify(p.functionResponse.response ?? {}) });
    }
    if (text) messages.push({ role: 'user', content: text });
  }
  return messages;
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
        stream: false,
        think: false,
        keep_alive: '30m',
        messages: toOllamaMessages(contents, config?.systemInstruction),
        tools: declarations.map((d: any) => ({ type: 'function', function: { ...d, parameters: toJsonSchema(d.parameters) } })),
        options: { num_ctx: contextTokens, temperature: 0 },
      }),
    });
    const data: any = await response.json().catch(() => null);
    if (!response.ok || !data?.message) {
      throw Object.assign(new Error(`Ollama: ${data?.error || `HTTP ${response.status}`}`), { status: response.status });
    }
    // Thà báo lỗi còn hơn trả lời thiếu hướng dẫn hoặc thiếu điều luật vì ngữ cảnh đã bị cắt.
    if ((data.prompt_eval_count ?? 0) + (data.eval_count ?? 0) >= contextTokens) {
      throw new Error('Hội thoại dài hơn ngữ cảnh của model. Hãy bắt đầu cuộc trò chuyện mới.');
    }
    const parts: Part[] = [
      ...(data.message.content ? [{ text: data.message.content }] : []),
      ...(data.message.tool_calls ?? []).map((c: any) => ({ functionCall: { name: c.function?.name, args: c.function?.arguments ?? {} } })),
    ];
    return {
      candidates: [{ content: { role: 'model', parts } }],
      usageMetadata: { promptTokenCount: data.prompt_eval_count, candidatesTokenCount: data.eval_count },
    } as GenerateContentResponse;
  };
  return { models: { generateContent } } as unknown as Pick<GoogleGenAI, 'models'>;
}
