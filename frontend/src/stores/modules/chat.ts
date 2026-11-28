import type {
  ChatResponse,
  ConversationDetailResponse,
  ConversationListItem,
  SafetyNotice,
  UserRiskView,
  UserTopicView,
} from '@/api/types';
import { defineStore } from 'pinia';
import { ref } from 'vue';
import {
  fetchConversation,
  fetchConversations,
  fetchLatestConversation,
  streamChat,
} from '@/api/chat';

export interface ChatMessage {
  role: 'user' | 'assistant' | 'system';
  content: string;
  createdAt: string;
}

export const useChatStore = defineStore('chat', () => {
  const messages = ref<ChatMessage[]>([]);
  const conversations = ref<ConversationListItem[]>([]);
  const loading = ref(false);
  const risk = ref<UserRiskView | null>(null);
  const topic = ref<UserTopicView | null>(null);
  const safetyNotice = ref<SafetyNotice | null>(null);
  const modelBackend = ref<'deepseek' | 'fallback' | null>(null);
  const conversationId = ref<number | null>(null);
  const conversationTitle = ref<string>('新会话');
  const summaryText = ref<string | null>(null);

  function append(role: ChatMessage['role'], content: string) {
    messages.value.push({ role, content, createdAt: new Date().toISOString() });
    return messages.value.length - 1;
  }

  function hydrateDetail(detail: ConversationDetailResponse) {
    conversationId.value = detail.id;
    conversationTitle.value = detail.title || '新会话';
    messages.value = detail.messages.map(item => ({
      role: item.role,
      content: item.content,
      createdAt: item.created_at,
    }));
    risk.value = detail.risk;
    topic.value = detail.topic;
    safetyNotice.value = detail.safety_notice;
    summaryText.value = detail.summary_text;
  }

  async function loadConversations() {
    try {
      conversations.value = await fetchConversations();
    }
    catch {
      conversations.value = [];
    }
  }

  async function selectConversation(id: number) {
    const detail = await fetchConversation(id);
    hydrateDetail(detail);
  }

  async function loadLatestConversation() {
    const detail = await fetchLatestConversation();
    hydrateDetail(detail);
    return detail;
  }

  function applyDone(response: ChatResponse) {
    conversationId.value = response.conversation_id;
    risk.value = response.risk;
    topic.value = response.topic;
    safetyNotice.value = response.safety_notice;
    modelBackend.value = response.model_backend;
    if (response.topic.session_status === 'ended') {
      summaryText.value = response.assistant_reply;
    }
  }

  async function sendStream(message: string) {
    append('user', message);
    const assistantIndex = append('assistant', '');
    loading.value = true;
    try {
      await streamChat(message, conversationId.value, {
        onMeta(meta) {
          conversationId.value = meta.conversation_id;
          risk.value = meta.risk;
          topic.value = meta.topic;
          safetyNotice.value = meta.safety_notice;
          modelBackend.value = meta.model_backend;
        },
        onDelta(text) {
          const target = messages.value[assistantIndex];
          if (target) {
            target.content += text;
          }
        },
        onDone(done) {
          const target = messages.value[assistantIndex];
          if (target && done.assistant_reply) {
            target.content = done.assistant_reply;
          }
          applyDone(done);
        },
      });
      await loadConversations();
    }
    catch (error) {
      const target = messages.value[assistantIndex];
      if (target && !target.content.trim()) {
        messages.value.splice(assistantIndex, 1);
      }
      const text = error instanceof Error ? error.message.trim() : '';
      append('system', text ? `请求失败：${text}` : '请求失败：网络或服务未返回错误信息');
      throw error;
    }
    finally {
      loading.value = false;
    }
  }

  function clear() {
    conversationId.value = null;
    conversationTitle.value = '新会话';
    messages.value = [];
    risk.value = null;
    topic.value = null;
    safetyNotice.value = null;
    modelBackend.value = null;
    summaryText.value = null;
  }

  return {
    messages,
    conversations,
    conversationId,
    conversationTitle,
    loading,
    risk,
    topic,
    safetyNotice,
    modelBackend,
    summaryText,
    append,
    hydrateDetail,
    loadConversations,
    selectConversation,
    loadLatestConversation,
    sendStream,
    clear,
  };
});
