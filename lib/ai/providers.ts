import {
  customProvider,
  defaultSettingsMiddleware,
  type LanguageModelV1Middleware,
  wrapLanguageModel,
} from 'ai';
import { createAnthropic } from '@ai-sdk/anthropic';
import { xai } from '@ai-sdk/xai';
import { isTestEnvironment } from '../constants';
import {
  artifactModel,
  chatModel,
  reasoningModel,
  titleModel,
} from './models.test';

// ponytail: @ai-sdk/anthropic v1 only emits thinking.type "enabled", which Claude 5.x rejects
// in favour of "adaptive" + output_config.effort. Drop this fetch once on AI SDK 5.
const adaptiveThinkingFetch: typeof fetch = (input, init) => {
  if (typeof init?.body !== 'string') return fetch(input, init);
  const body = JSON.parse(init.body);
  if (body.thinking?.type !== 'enabled') return fetch(input, init);
  body.thinking = { type: 'adaptive', display: 'summarized' };
  body.output_config = { ...body.output_config, effort: 'high' };
  return fetch(input, { ...init, body: JSON.stringify(body) });
};

const anthropic = createAnthropic({ fetch: adaptiveThinkingFetch });

// AI SDK v4 always sends temperature 0, which Claude 5.x models reject.
const dropTemperature: LanguageModelV1Middleware = {
  transformParams: async ({ params }) => ({
    ...params,
    temperature: undefined,
  }),
};

const claude = (
  modelId: string,
  ...middleware: Array<LanguageModelV1Middleware>
) =>
  wrapLanguageModel({
    model: anthropic(modelId),
    middleware: [dropTemperature, ...middleware],
  });

export const myProvider = isTestEnvironment
  ? customProvider({
      languageModels: {
        'chat-model': chatModel,
        'chat-model-reasoning': reasoningModel,
        'title-model': titleModel,
        'artifact-model': artifactModel,
      },
    })
  : customProvider({
      languageModels: {
        'chat-model': claude('claude-sonnet-5-5'),
        'chat-model-reasoning': claude(
          'claude-sonnet-5-5',
          defaultSettingsMiddleware({
            settings: {
              providerMetadata: {
                anthropic: {
                  thinking: { type: 'enabled', budgetTokens: 8000 },
                },
              },
            },
          }),
        ),
        'title-model': claude('claude-haiku-5-5'),
        'artifact-model': claude('claude-sonnet-5-5'),
      },
      imageModels: {
        'small-model': xai.image('grok-2-image'),
      },
    });
