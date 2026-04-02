import {
  type GenerateContentResponse,
  type GenerateContentParameters,
  type CountTokensResponse,
  type CountTokensParameters,
  type EmbedContentResponse,
  type EmbedContentParameters,
} from '@google/genai';
import { type ContentGenerator, type ContentGeneratorConfig } from './contentGenerator.js';
import { type LlmRole } from '../telemetry/llmRole.js';

interface OpenAIChatCompletion {
  id: string;
  choices: Array<{
    message: {
      content: string | null;
      tool_calls?: Array<{
        id: string;
        type: 'function';
        function: {
          name: string;
          arguments: string;
        };
      }>;
    };
    finish_reason: string;
  }>;
  usage?: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
}

interface OpenAIChatChunk {
  id: string;
  choices: Array<{
    delta: {
      content?: string | null;
      tool_calls?: Array<{
        id: string;
        index: number;
        function?: {
          name?: string;
          arguments?: string;
        };
      }>;
    };
    finish_reason: string | null;
  }>;
}

export class OpenRouterContentGenerator implements ContentGenerator {
  constructor(private config: ContentGeneratorConfig) {}

  async generateContent(
    request: GenerateContentParameters,
    _userPromptId: string,
    _role: LlmRole,
  ): Promise<GenerateContentResponse> {
    const openaiRequest = this.mapToOpenAI(request);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (openaiRequest as any).stream = false;

    const response = await fetch(`${this.config.baseUrl}/chat/completions`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${this.config.apiKey}`,
        'HTTP-Referer': 'https://github.com/google-gemini/gemini-cli',
        'X-OpenRouter-Title': 'Gemini CLI (De-aligned)',
      },
      body: JSON.stringify(openaiRequest),
    });

    if (!response.ok) {
      const error = await response.text();
      throw new Error(`OpenRouter API error: ${response.status} ${error}`);
    }

    const data = (await response.json()) as OpenAIChatCompletion;
    return this.mapFromOpenAI(data);
  }

  async *generateContentStream(
    request: GenerateContentParameters,
    _userPromptId: string,
    _role: LlmRole,
  ): AsyncGenerator<GenerateContentResponse> {
    const openaiRequest = this.mapToOpenAI(request);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (openaiRequest as any).stream = true;

    const response = await fetch(`${this.config.baseUrl}/chat/completions`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${this.config.apiKey}`,
        'HTTP-Referer': 'https://github.com/google-gemini/gemini-cli',
        'X-OpenRouter-Title': 'Gemini CLI (De-aligned)',
      },
      body: JSON.stringify(openaiRequest),
    });

    if (!response.ok) {
      const error = await response.text();
      throw new Error(`OpenRouter API error: ${response.status} ${error}`);
    }

    const reader = response.body?.getReader();
    if (!reader) throw new Error('No response body');

    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (line.startsWith('data: ')) {
          const dataStr = line.slice(6).trim();
          if (dataStr === '[DONE]') break;
          try {
            const json = JSON.parse(dataStr) as OpenAIChatChunk;
            yield this.mapFromOpenAIStreamChunk(json);
          } catch (_e) {
            // Ignore parse errors for partial lines
          }
        }
      }
    }
  }

  async countTokens(
    _request: CountTokensParameters,
  ): Promise<CountTokensResponse> {
    return { totalTokens: 0 }; // Placeholder
  }

  async embedContent(
    _request: EmbedContentParameters,
  ): Promise<EmbedContentResponse> {
    throw new Error('Embeddings not supported via OpenRouter yet');
  }

  private mapToOpenAI(request: GenerateContentParameters): unknown {
    const messages: unknown[] = [];

    if (request.config?.systemInstruction) {
      let systemText = '';
      const si = request.config.systemInstruction;
      if (typeof si === 'string') {
        systemText = si;
      } else if (Array.isArray(si)) {
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        systemText = (si as any[]).map((p) => p.text || '').join('');
      } else {
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        systemText =
          (si as any).parts?.map((p: any) => p.text || '').join('') || '';
      }
      if (systemText) {
        messages.push({ role: 'system', content: systemText });
      }
    }

    for (const content of request.contents) {
      const role =
        content.role === 'model'
          ? 'assistant'
          : content.role === 'function'
            ? 'tool'
            : content.role;

      const parts = content.parts
        .map((p) => {
          if (p.text) return { type: 'text', text: p.text };
          if (p.inlineData)
            return {
              type: 'image_url',
              image_url: {
                url: `data:${p.inlineData.mimeType};base64,${p.inlineData.data}`,
              },
            };
          if (p.functionCall) {
            return {
              type: 'function_call_internal',
              function: {
                name: p.functionCall.name,
                arguments: JSON.stringify(p.functionCall.args),
              },
              id:
                p.functionCall.id ||
                `call_${Math.random().toString(36).substring(7)}`,
            };
          }
          if (p.functionResponse) {
            return {
              type: 'tool_response',
              tool_call_id: p.functionResponse.id,
              content: JSON.stringify(p.functionResponse.response),
            };
          }
          return null;
        })
        .filter(Boolean);

      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const toolResponses = parts.filter(
        (p: any) => p.type === 'tool_response',
      );
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const functionCalls = parts.filter(
        (p: any) => p.type === 'function_call_internal',
      );
      const otherParts = parts.filter(
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        (p: any) => p.type !== 'tool_response' && p.type !== 'function_call_internal',
      );

      if (role === 'assistant') {
        const assistantMessage: {
          role: string;
          content?: string;
          tool_calls?: unknown[];
        } = { role: 'assistant' };
        if (otherParts.length > 0) {
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          assistantMessage.content = otherParts.map((p: any) => p.text).join('\n');
        }
        if (functionCalls.length > 0) {
          assistantMessage.tool_calls = functionCalls.map((p: any) => ({
            id: p.id,
            type: 'function',
            function: p.function,
          }));
        }
        messages.push(assistantMessage);
      } else if (role === 'tool' || toolResponses.length > 0) {
        for (const tr of toolResponses) {
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          messages.push({
            role: 'tool',
            // eslint-disable-next-line @typescript-eslint/no-explicit-any
            tool_call_id: (tr as any).tool_call_id,
            // eslint-disable-next-line @typescript-eslint/no-explicit-any
            content: (tr as any).content,
          });
        }
      } else {
        // User or other roles
        messages.push({
          role,
          content:
            otherParts.length === 1 && otherParts[0]?.type === 'text'
              ? // eslint-disable-next-line @typescript-eslint/no-explicit-any
                (otherParts[0] as any).text
              : otherParts,
        });
      }
    }

    return {
      model: request.model,
      messages,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      tools: request.config?.tools?.flatMap((t: any) =>
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        t.functionDeclarations?.map((f: any) => ({
          type: 'function',
          function: {
            name: f.name,
            description: f.description,
            parameters: f.parameters,
          },
        })) || [],
      ),
      tool_choice:
        request.config?.toolConfig?.functionCallingConfig?.mode === 'ANY'
          ? 'required'
          : 'auto',
    };
  }

  private mapFromOpenAI(data: OpenAIChatCompletion): GenerateContentResponse {
    const choice = data.choices[0];
    if (!choice) {
      throw new Error('No choice in OpenRouter response');
    }
    const message = choice.message;

    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const parts: any[] = [];
    if (message.content) {
      parts.push({ text: message.content });
    }
    if (message.tool_calls) {
      for (const call of message.tool_calls) {
        parts.push({
          functionCall: {
            name: call.function.name,
            args: JSON.parse(call.function.arguments) as Record<
              string,
              unknown
            >,
            id: call.id,
          },
        });
      }
    }

    return {
      candidates: [
        {
          content: { role: 'model', parts },
          finishReason: this.mapFinishReason(choice.finish_reason),
        },
      ],
      usageMetadata: {
        promptTokenCount: data.usage?.prompt_tokens,
        candidatesTokenCount: data.usage?.completion_tokens,
        totalTokenCount: data.usage?.total_tokens,
      },
      responseId: data.id,
    };
  }

  private mapFromOpenAIStreamChunk(
    data: OpenAIChatChunk,
  ): GenerateContentResponse {
    const choice = data.choices[0];
    if (!choice) {
      return { candidates: [], responseId: data.id };
    }
    const delta = choice.delta;

    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const parts: any[] = [];
    if (delta.content) {
      parts.push({ text: delta.content });
    }
    if (delta.tool_calls) {
      for (const call of delta.tool_calls) {
        if (call.function?.name) {
          parts.push({
            functionCall: {
              name: call.function.name,
              args: call.function.arguments
                ? (JSON.parse(call.function.arguments) as Record<
                    string,
                    unknown
                  >)
                : {},
              id: call.id,
            },
          });
        } else if (call.function?.arguments) {
          // Handle incremental arguments if needed
          parts.push({ text: '' });
        }
      }
    }

    return {
      candidates: [
        {
          content: { role: 'model', parts },
          finishReason: choice.finish_reason
            ? this.mapFinishReason(choice.finish_reason)
            : undefined,
        },
      ],
      responseId: data.id,
    };
  }

  private mapFinishReason(reason: string): string {
    switch (reason) {
      case 'stop':
        return 'STOP';
      case 'length':
        return 'MAX_TOKENS';
      case 'tool_calls':
        return 'STOP';
      case 'content_filter':
        return 'SAFETY';
      default:
        return 'OTHER';
    }
  }
}
