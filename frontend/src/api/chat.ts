import type {
  ChatResponse,
  ChatStreamMeta,
  ConversationDetailResponse,
  ConversationListItem,
} from './types';
import { apiRequest } from './client';
import { useUserStore } from '@/stores';

export function sendChat(message: string, conversationId: number | null) {
  return apiRequest<ChatResponse>('/api/chat', {
    method: 'POST',
    body: JSON.stringify({ message, conversation_id: conversationId }),
  });
}

export function fetchConversations() {
  return apiRequest<ConversationListItem[]>('/api/conversations');
}

export function fetchConversation(conversationId: number) {
  return apiRequest<ConversationDetailResponse>(`/api/conversations/${conversationId}`);
}

export function fetchLatestConversation() {
  return apiRequest<ConversationDetailResponse>('/api/conversations/latest');
}

export interface StreamHandlers {
  onMeta?: (meta: ChatStreamMeta) => void;
  onDelta?: (text: string) => void;
  onDone?: (done: ChatResponse) => void;
}

export async function streamChat(
  message: string,
  conversationId: number | null,
  handlers: StreamHandlers,
): Promise<void> {
  const userStore = useUserStore();
  const headers = new Headers({
    'Content-Type': 'application/json',
    'Accept': 'text/event-stream',
  });
  if (userStore.token) {
    headers.set('Authorization', `Bearer ${userStore.token}`);
  }

  const response = await fetch('/api/chat/stream', {
    method: 'POST',
    headers,
    body: JSON.stringify({ message, conversation_id: conversationId }),
  });

  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    if (response.status === 401) {
      userStore.logout();
      throw new Error('您的登录已过期，请重新登录');
    }
    const detail = typeof payload?.detail === 'string' ? payload.detail : response.statusText;
    throw new Error(detail || `HTTP ${response.status}`);
  }

  const reader = response.body?.getReader();
  if (!reader) {
    throw new Error('浏览器不支持流式响应');
  }

  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const dispatchFrame = (rawFrame: string) => {
    const lines = rawFrame.split(/\r?\n/);
    let eventName = 'message';
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      }
      else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (!dataLines.length) return;
    const jsonText = dataLines.join('\n');
    const parsed = JSON.parse(jsonText);
    if (eventName === 'meta') {
      handlers.onMeta?.(parsed as ChatStreamMeta);
    }
    else if (eventName === 'delta') {
      handlers.onDelta?.(String(parsed.text || ''));
    }
    else if (eventName === 'done') {
      handlers.onDone?.(parsed as ChatResponse);
    }
    else if (eventName === 'error') {
      throw new Error(String(parsed.detail || '流式生成失败'));
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    buffer += decoder.decode(value ?? new Uint8Array(), { stream: !done });

    let sepIndex = buffer.indexOf('\n\n');
    while (sepIndex !== -1) {
      const frame = buffer.slice(0, sepIndex).trim();
      buffer = buffer.slice(sepIndex + 2);
      if (frame) {
        dispatchFrame(frame);
      }
      sepIndex = buffer.indexOf('\n\n');
    }

    if (done) {
      const trailing = buffer.trim();
      if (trailing) {
        dispatchFrame(trailing);
      }
      break;
    }
  }
}
