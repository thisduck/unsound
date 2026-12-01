import { ModelInfo } from "./api";
import { Icon } from "./ui";

/// What happens to text or audio sent to a model that doesn't run on this Mac:
/// whether the provider trains on it and how long it keeps it, summarized
/// from each provider's own documentation. Re-check and update the date when
/// adding a provider or when their terms change.
const CHECKED = "December 1, 2026";

export interface DataPolicy {
  who: string;
  training: string;
  retention: string;
}

/// Hosted models in the library, by `ModelInfo.provider` and what is sent:
/// text to language models, a dictation's audio to speech models.
const PROVIDERS: Record<string, { llm?: DataPolicy; stt?: DataPolicy }> = {
  fireworks: {
    llm: {
      who: "Fireworks",
      training: "Doesn't train on your text.",
      retention:
        "Keeps no copy of prompts or replies for these open models: they exist only in memory while a request runs (a prompt cache can hold them for a few minutes). It logs usage such as token counts, and may keep data where the law requires it or to stop abuse.",
    },
  },
  groq: {
    stt: {
      who: "Groq",
      training: "Doesn't train on your audio or transcripts.",
      retention:
        "Doesn't store them by default, but may keep logs up to 30 days to fix problems or stop abuse. Turn on zero data retention in your Groq console to prevent that.",
    },
  },
  openai: {
    stt: {
      who: "OpenAI transcription",
      training: "Doesn't train on API data unless your organization opts in.",
      retention: "Keeps no logs for transcription: neither the audio nor the transcript is stored.",
    },
    llm: {
      who: "OpenAI API",
      training: "Doesn't train on API data unless your organization opts in.",
      retention:
        "Keeps prompts and replies up to 30 days to check for abuse. Zero retention needs OpenAI's approval.",
    },
  },
};

/// The assistant's other places to run, by `AssistantSettings.backend`.
const ASSISTANT_BACKENDS: Record<string, DataPolicy | undefined> = {
  openai: PROVIDERS.openai.llm,
  anthropic: {
    who: "Anthropic API",
    training: "Doesn't train on API data without your permission.",
    retention:
      "Deletes prompts and replies within 30 days; content flagged as abuse can be kept up to 2 years. Zero retention needs Anthropic's approval.",
  },
  claude: {
    who: "Your Claude subscription",
    training:
      "On Free, Pro and Max plans, Anthropic trains on your chats if you allow it in Claude's privacy settings. Team and Enterprise plans don't by default.",
    retention: "With training allowed, chats are kept up to 5 years; otherwise deleted chats leave Anthropic within 30 days.",
  },
  codex: {
    who: "Your ChatGPT subscription",
    training:
      "On Free, Plus and Pro plans, OpenAI trains on your conversations unless you turn off “Improve the model for everyone”. Business and Enterprise plans don't by default.",
    retention: "Deleted conversations are removed within 30 days.",
  },
  compatible: {
    who: "This provider",
    training: "Training and retention follow the provider's own terms.",
    retention: "Check them before sending meeting content. A server on this Mac keeps everything local.",
  },
};

export const modelPolicy = (m?: ModelInfo): DataPolicy | undefined =>
  m?.provider ? PROVIDERS[m.provider]?.[m.kind === "stt" ? "stt" : "llm"] : undefined;

export const backendPolicy = (backend: string): DataPolicy | undefined => ASSISTANT_BACKENDS[backend];

/// The rules for the selected model; nothing for a model on this Mac.
export function DataPolicyNote({ policy }: { policy?: DataPolicy }) {
  if (!policy) return null;
  return (
    <div className="pref-row pref-note">
      <div className="alert" role="note">
        <Icon name="shield" />
        <div className="alert-body">
          <strong>{policy.who}:</strong> {policy.training} {policy.retention}{" "}
          <span className="faint">Checked {CHECKED}.</span>
        </div>
      </div>
    </div>
  );
}
