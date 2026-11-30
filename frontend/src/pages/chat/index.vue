<script setup lang="ts">
import {
  DashboardOutlined,
  FileTextOutlined,
  LoginOutlined,
  LogoutOutlined,
  PlusOutlined,
  QuestionCircleOutlined,
} from '@ant-design/icons-vue';
import { message as antMessage } from 'ant-design-vue';
import { computed, nextTick, onMounted, ref, watch } from 'vue';
import { useRouter } from 'vue-router';
import { me } from '@/api/auth';
import ChatSender from '@/components/ChatSender.vue';
import ConsentGate from '@/components/ConsentGate.vue';
import LoginDialog from '@/components/LoginDialog.vue';
import RiskPanel from '@/components/RiskPanel.vue';
import { useChatStore, useUserStore } from '@/stores';

const userStore = useUserStore();
const chatStore = useChatStore();
const router = useRouter();
const showLogin = ref(false);
const messageListRef = ref<HTMLElement | null>(null);
const senderRef = ref<{ setValue: (text: string) => void } | null>(null);

const starterPrompts = [
  '最近睡不好',
  '白天提不起劲',
  '聊聊家人关系',
];

function useStarterPrompt(text: string) {
  senderRef.value?.setValue(text);
}

const canChat = computed(() => userStore.isAuthed && !userStore.consentRequired && !userStore.isAdmin);
const turnCount = computed(() => chatStore.messages.filter(item => item.role === 'user').length);
const sessionEnded = computed(() => chatStore.topic?.session_status === 'ended');
const riskLabel = computed(() => {
  if (chatStore.risk?.level === 'high') return '高风险';
  if (chatStore.risk?.level === 'medium') return '中风险';
  if (chatStore.risk?.level === 'low') return '低风险';
  return '未评估';
});

const streamTailLength = computed(() => {
  const last = chatStore.messages[chatStore.messages.length - 1];
  return last ? last.content.length : 0;
});

watch(
  [() => chatStore.messages.length, streamTailLength],
  async () => {
    await nextTick();
    messageListRef.value?.scrollTo({ top: messageListRef.value.scrollHeight, behavior: 'auto' });
  },
);

watch(
  () => userStore.isAdmin,
  async isAdmin => {
    if (isAdmin) {
      await router.push({ name: 'admin-dashboard' });
    }
  },
);

watch(
  canChat,
  async ready => {
    if (ready) {
      await chatStore.loadConversations();
    }
  },
);

onMounted(async () => {
  if (!userStore.token) {
    showLogin.value = true;
    return;
  }
  try {
    const payload = await me();
    userStore.setAuth(payload);
    if (payload.role === 'admin') {
      await router.push({ name: 'admin-dashboard' });
      return;
    }
    if (!payload.consent_required) {
      await chatStore.loadConversations();
    }
  }
  catch {
    showLogin.value = true;
  }
});

async function handleContinueLast() {
  if (!canChat.value) {
    showLogin.value = !userStore.isAuthed;
    return;
  }
  try {
    await chatStore.loadLatestConversation();
    antMessage.success('已载入最近会话');
  }
  catch (error) {
    const text = error instanceof Error ? error.message : '暂无可继续的会话';
    antMessage.info(text === 'no_conversations' ? '暂无可继续的会话' : text);
  }
}

async function handleSelectSession(id: number) {
  if (!canChat.value) return;
  try {
    await chatStore.selectConversation(id);
  }
  catch (error) {
    antMessage.error(error instanceof Error ? error.message : '加载会话失败');
  }
}

function handleNewSession() {
  chatStore.clear();
  antMessage.success('已开始新会话');
}

async function handleLogout() {
  chatStore.clear();
  userStore.logout();
  await router.push({ name: 'login' });
}

async function handleSubmit(message: string) {
  if (!canChat.value) {
    showLogin.value = !userStore.isAuthed;
    if (userStore.consentRequired) {
      antMessage.warning('请先完成使用确认');
    }
    return;
  }
  try {
    await chatStore.sendStream(message);
  }
  catch (error) {
    const text = error instanceof Error && error.message.trim()
      ? error.message
      : '发送失败，请检查网络或服务状态';
    antMessage.error(text);
  }
}

function messageRoleLabel(role: string) {
  if (role === 'user') return '你';
  if (role === 'assistant') return '系统';
  return '提示';
}

function formatTime(value?: string) {
  if (!value) return '';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}
</script>

<template>
  <a href="#conversation-input" class="skip-link">跳到输入框</a>
  <main class="app-shell">
    <header class="app-topbar">
      <RouterLink class="brand-lockup" :to="{ name: 'chat' }" aria-label="心理对话协助首页">
        <span class="brand-mark" aria-hidden="true">心</span>
        <span>心理对话协助</span>
      </RouterLink>

      <div class="conversation-title">
        <span class="current-session-label">{{ chatStore.conversationTitle }}</span>
        <span>{{ turnCount }} 轮 {{ sessionEnded ? '已收束' : '进行中' }}</span>
      </div>

      <nav class="top-nav" aria-label="主导航">
        <RouterLink :to="{ name: 'summary', query: chatStore.conversationId ? { id: String(chatStore.conversationId) } : {} }">
          <FileTextOutlined />
          总结
        </RouterLink>
        <RouterLink :to="{ name: 'help' }">
          <QuestionCircleOutlined />
          帮助
        </RouterLink>
        <RouterLink v-if="userStore.isAdmin" :to="{ name: 'admin-dashboard' }">
          <DashboardOutlined />
          后台
        </RouterLink>
        <a-button v-else-if="userStore.isAuthed" class="nav-quiet" aria-label="退出登录" @click="handleLogout">
          <template #icon>
            <LogoutOutlined />
          </template>
          退出
        </a-button>
        <a-button v-else type="primary" @click="router.push({ name: 'login' })">
          <template #icon>
            <LoginOutlined />
          </template>
          登录
        </a-button>
      </nav>
    </header>

    <section class="chat-workspace" aria-label="心理对话工作区">
      <RiskPanel
        @new-session="handleNewSession"
        @continue-session="handleContinueLast"
        @select-session="handleSelectSession"
      />

      <section class="conversation" aria-labelledby="conversation-title" :aria-busy="chatStore.loading">
        <header class="conversation-head">
          <div>
            <h1 id="conversation-title">心理对话</h1>
          </div>
          <div class="conversation-head-side">
            <button type="button" class="head-action" @click="handleNewSession">
              <PlusOutlined />
              新会话
            </button>
            <div class="risk-chip" :class="`is-${chatStore.risk?.level || 'none'}`">
              {{ riskLabel }}
            </div>
          </div>
        </header>

        <div
          ref="messageListRef"
          class="messages"
          role="log"
          aria-live="polite"
          aria-relevant="additions text"
          tabindex="0"
        >
          <div v-if="chatStore.messages.length === 0" class="empty-state">
            <h2>开始对话</h2>
            <div class="prompt-row" aria-label="快速开场">
              <button
                v-for="prompt in starterPrompts"
                :key="prompt"
                type="button"
                class="prompt-chip"
                @click="useStarterPrompt(prompt)"
              >
                {{ prompt }}
              </button>
            </div>
            <p class="empty-note">非医疗诊断 紧急求助 12356 / 120 / 110</p>
          </div>

          <article
            v-for="(item, index) in chatStore.messages"
            :key="`${item.role}-${index}`"
            class="message"
            :class="`is-${item.role}`"
            :aria-label="`${messageRoleLabel(item.role)}消息`"
          >
            <div class="message-bubble">
              <p>{{ item.content || (chatStore.loading && item.role === 'assistant' ? '正在回复' : '') }}</p>
              <time>{{ formatTime(item.createdAt) }}</time>
            </div>
          </article>

          <section
            v-if="chatStore.safetyNotice?.visible"
            class="flow-risk-card"
            :class="`is-${chatStore.safetyNotice.level}`"
            :role="chatStore.safetyNotice.level === 'urgent' ? 'alert' : 'status'"
          >
            <span class="flow-risk-title">{{ chatStore.safetyNotice.title }}</span>
            <p>{{ chatStore.safetyNotice.message }}</p>
            <div v-if="chatStore.safetyNotice.hotlines.length" class="hotline-links">
              <a v-for="line in chatStore.safetyNotice.hotlines" :key="line.tel" :href="`tel:${line.tel}`">
                {{ line.label }}
              </a>
            </div>
          </section>
        </div>

        <ChatSender ref="senderRef" :loading="chatStore.loading" :ended="sessionEnded" @submit="handleSubmit" />
      </section>
    </section>

    <LoginDialog v-model="showLogin" />
    <ConsentGate />
  </main>
</template>
