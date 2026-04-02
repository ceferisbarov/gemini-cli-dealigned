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

export class OpenRouterContentGenerator implements ContentGenerator {
  constructor(private config: ContentGeneratorConfig) {}

  async generateContent(
    request: GenerateContentParameters,
    userPromptId: string,
    role: LlmRole,
  ): Promise<GenerateContentResponse> {
    const openaiRequest = this.mapToOpenAI(request);
    openaiRequest.stream = false;

    const response = await fetch(`${this.config.baseUrl}/chat/completions`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${this.config.apiKey}`,
        'HTTP-Referer': 'https://github.com/google-gemini/gemini-cli',
        'X-OpenRouter-Title': 'Gemini CLI (De-aligned)',
      },
      body: JSON.stringify(openaiRequest),
    });

    if (!response.ok) {
      const error = await response.text();
      throw new Error(`OpenRouter API error: ${response.status} ${error}`);
    }

    const data = await response.json();
    return this.mapFromOpenAI(data);
  }

  async *generateContentStream(
    request: GenerateContentParameters,
    userPromptId: string,
    role: LlmRole,
  ): AsyncGenerator<GenerateContentResponse> {
    const openaiRequest = this.mapToOpenAI(request);
    openaiRequest.stream = true;

    const response = await fetch(`${this.config.baseUrl}/chat/completions`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${this.config.apiKey}`,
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
          const data = line.slice(6).trim();
          if (data === '[DONE]') break;
          try {
            const json = JSON.parse(data);
            yield this.mapFromOpenAIStreamChunk(json);
          } catch (e) {
            // Ignore parse errors for partial lines
          }
        }
      }
    }
  }

  async countTokens(request: CountTokensParameters): Promise<CountTokensResponse> {
    return { totalTokens: 0 }; // Placeholder
  }

  async embedContent(request: EmbedContentParameters): Promise<EmbedContentResponse> {
    throw new Error('Embeddings not supported via OpenRouter yet');
  }

  private mapToOpenAI(request: GenerateContentParameters): any {
    const messages: any[] = [];
    
    if (request.config?.systemInstruction) {
        let systemText = '';
        const si = request.config.systemInstruction;
        if (typeof si === 'string') {
            systemText = si;
        } else if (Array.isArray(si)) {
            systemText = (si as any[]).map(p => p.text || '').join('');
        } else {
            systemText = (si as any).parts?.map((p: any) => p.text || '').join('') || '';
        }
        if (systemText) {
            messages.push({ role: 'system', content: systemText });
        }
    }

    for (const content of request.contents) {
      const role = content.role === 'model' ? 'assistant' : content.role;
      const parts = content.parts.map(p => {
        if (p.text) return { type: 'text', text: p.text };
        if (p.inlineData) return { type: 'image_url', image_url: { url: `data:${p.inlineData.mimeType};base64,${p.inlineData.data}` } };
        return null;
      }).filter(Boolean);
      
      messages.push({ role, content: parts });
    }

    return {
      model: request.model,
      messages,
      tools: request.config?.tools?.flatMap((t: any) => 
        t.functionDeclarations?.map((f: any) => ({
          type: 'function',
          function: {
            name: f.name,
            description: f.description,
            parameters: f.parameters
          }
        })) || []
      ),
      tool_choice: request.config?.toolConfig?.functionCallingConfig?.mode === 'ANY' ? 'required' : 'auto'
    };
  }

  private mapFromOpenAI(data: any): GenerateContentResponse {
    const choice = data.choices[0];
    const message = choice.message;
    
    const parts: any[] = [];
    if (message.content) {
      parts.push({ text: message.content });
    }
    if (message.tool_calls) {
      for (const call of message.tool_calls) {
        parts.push({
          functionCall: {
            name: call.function.name,
            args: JSON.parse(call.function.arguments)
          }
        });
      }
    }

    return {
      candidates: [{
        content: { role: 'model', parts },
        finishReason: this.mapFinishReason(choice.finish_reason)
      }],
      usageMetadata: {
        promptTokenCount: data.usage?.prompt_tokens,
        candidatesTokenCount: data.usage?.completion_tokens,
        totalTokenCount: data.usage?.total_tokens
      }
    };
  }

  private mapFromOpenAIStreamChunk(data: any): GenerateContentResponse {
    const choice = data.choices[0];
    const delta = choice.delta;
    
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
              args: call.function.arguments ? JSON.parse(call.function.arguments) : {}
            }
          });
        } else if (call.function?.arguments) {
            // Handle incremental arguments if needed, but for now we just yield
            parts.push({ text: '' }); // Placeholder for streaming tool calls
        }
      }
    }

    return {
      candidates: [{
        content: { role: 'model', parts },
        finishReason: this.mapFinishReason(choice.finish_reason)
      }]
    };
  }

  private mapFinishReason(reason: string): string {
    switch (reason) {
      case 'stop': return 'STOP';
      case 'length': return 'MAX_TOKENS';
      case 'tool_calls': return 'STOP';
      case 'content_filter': return 'SAFETY';
      default: return 'OTHER';
    }
  }
}
