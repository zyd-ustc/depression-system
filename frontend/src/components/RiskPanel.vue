<script setup lang="ts">
import { HistoryOutlined, LogoutOutlined, PlusOutlined } from '@ant-design/icons-vue';
import { computed } from 'vue';
import { useRouter } from 'vue-router';
import { useChatStore, useUserStore } from '@/stores';

const chatStore = useChatStore();
const userStore = useUserStore();
const router = useRouter();

defineEmits<{
  'new-session': [];
  'continue-session': [];
  'select-session': [id: number];
}>();

const stage = computed(() => {
  if (!chatStore.topic) return '-';
  if (chatStore.topic.stage === 'warmup') {
    return `预热 ${chatStore.topic.warmup_turns}/${chatStore.topic.max_warmup_turns}`;
  }
  return '深入梳理';
});
const currentTopic = computed(() => chatStore.topic?.current_topic ?? '-');
const safetyNotice = computed(() => chatStore.safetyNotice?.visible ? chatStore.safetyNotice : null);
const riskLabel = computed(() => {
  const level = chatStore.risk?.level;
  if (level === 'high') return '高风险';
  if (level === 'medium') return '中风险';
  if (level === 'low') return '低风险';
  return '未评估';
});

async function logout() {
  chatStore.clear();
  userStore.logout();
  await router.push({ name: 'login' });
}
</script>

<template>
  <aside class="chat-sidebar" aria-labelledby="risk-panel-title">
    <header>
      <div class="profile-row">
        <span class="avatar" aria-hidden="true">{{ (userStore.username || '访').slice(0, 1) }}</span>
        <div>
          <h2 id="risk-panel-title">{{ userStore.username || '未登录' }}</h2>
          <p>{{ userStore.isAdmin ? '管理员' : '来访者' }}</p>
        </div>
      </div>
      <a-button v-if="userStore.isAuthed" type="text" danger aria-label="退出当前账号" @click="logout">
        <template #icon>
          <LogoutOutlined />
        </template>
      </a-button>
    </header>

    <nav class="sidebar-actions" aria-label="会话操作">
      <a-button block @click="$emit('new-session')">
        <template #icon>
          <PlusOutlined />
        </template>
        开始新会话
      </a-button>
      <a-button block @click="$emit('continue-session')">
        <template #icon>
          <HistoryOutlined />
        </template>
        载入最近会话
      </a-button>
    </nav>

    <section class="side-section" aria-labelledby="session-list-title">
      <h3 id="session-list-title">历史会话</h3>
      <div v-if="chatStore.conversations.length" class="session-list-scroll">
        <button
          v-for="item in chatStore.conversations"
          :key="item.id"
          type="button"
          class="session-item"
          :class="{ 'is-active': item.id === chatStore.conversationId }"
          @click="$emit('select-session', item.id)"
        >
          <span>#{{ item.id }} · {{ item.title }}</span>
          <small>{{ item.turn_count }} 轮 · {{ item.session_status === 'ended' ? '已收束' : '进行中' }}</small>
        </button>
      </div>
      <p v-else class="empty-copy">暂无历史会话</p>
    </section>

    <section class="side-section" aria-labelledby="risk-status-title">
      <div class="risk-status" :class="`is-${chatStore.risk?.level || 'none'}`">
        <span id="risk-status-title">安全状态</span>
        <span class="risk-label">{{ riskLabel }}</span>
        <div class="risk-scale" aria-hidden="true">
          <i :class="{ 'is-on': chatStore.risk?.level === 'low' }" />
          <i :class="{ 'is-on': chatStore.risk?.level === 'medium' }" />
          <i :class="{ 'is-on': chatStore.risk?.level === 'high' }" />
        </div>
      </div>
      <dl class="compact-kv" aria-label="当前会话状态">
        <dt>阶段</dt>
        <dd>{{ stage }}</dd>
        <dt>当前焦点</dt>
        <dd>{{ currentTopic }}</dd>
      </dl>
    </section>

    <section
      v-if="safetyNotice"
      class="safety-notice"
      :class="`is-${safetyNotice.level}`"
      :role="safetyNotice.level === 'urgent' ? 'alert' : 'status'"
      aria-live="polite"
    >
      <span class="safety-title">{{ safetyNotice.title }}</span>
      <p>{{ safetyNotice.message }}</p>
      <ul v-if="safetyNotice.actions.length">
        <li v-for="action in safetyNotice.actions" :key="action">{{ action }}</li>
      </ul>
      <div v-if="safetyNotice.hotlines.length" class="hotline-links">
        <a v-for="line in safetyNotice.hotlines" :key="line.tel" :href="`tel:${line.tel}`">
          {{ line.label }}
        </a>
      </div>
    </section>
  </aside>
</template>
