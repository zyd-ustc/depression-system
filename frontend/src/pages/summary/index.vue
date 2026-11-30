<script setup lang="ts">
import type { ConversationDetailResponse } from '@/api/types';
import { ArrowLeftOutlined } from '@ant-design/icons-vue';
import { computed, onMounted, ref } from 'vue';
import { useRoute, useRouter } from 'vue-router';
import { fetchConversation, fetchLatestConversation } from '@/api/chat';
import { useChatStore } from '@/stores';

const route = useRoute();
const router = useRouter();
const chatStore = useChatStore();
const loading = ref(false);
const detail = ref<ConversationDetailResponse | null>(null);

const messages = computed(() => detail.value?.messages ?? []);
const userTurns = computed(() => messages.value.filter(item => item.role === 'user').length);
const assistantTurns = computed(() => messages.value.filter(item => item.role === 'assistant').length);
const startedAt = computed(() => messages.value[0]?.created_at || '');
const endedAt = computed(() => messages.value[messages.value.length - 1]?.created_at || '');
const durationText = computed(() => {
  if (!startedAt.value || !endedAt.value) return '暂未开始';
  const minutes = Math.max(1, Math.round((new Date(endedAt.value).getTime() - new Date(startedAt.value).getTime()) / 60000));
  return `${minutes} 分钟`;
});
const topicText = computed(() => {
  const covered = detail.value?.topic.covered_topics ?? [];
  if (covered.length) return covered.join(' / ');
  return detail.value?.topic.current_topic || '暂无';
});
const riskLevel = computed(() => detail.value?.risk.level ?? null);
const riskLabel = computed(() => {
  if (riskLevel.value === 'high') return '高风险';
  if (riskLevel.value === 'medium') return '中风险';
  if (riskLevel.value === 'low') return '低风险';
  return '未评估';
});
const riskCopy = computed(() => {
  if (riskLevel.value === 'high') return '检测到高风险信号 请立即联系亲友并拨打 12356 / 120 / 110';
  if (riskLevel.value === 'medium') return '检测到中风险信号 建议留意情绪变化或拨打 12356';
  if (riskLevel.value === 'low') return '当前低风险 按自身节奏继续梳理';
  return '完成对话后在此查看总结';
});

function formatDate(value: string) {
  if (!value) return '-';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '-';
  return date.toLocaleString();
}

onMounted(async () => {
  loading.value = true;
  try {
    const queryId = Number(route.query.id);
    const targetId = Number.isFinite(queryId) && queryId > 0 ? queryId : chatStore.conversationId;
    detail.value = targetId
      ? await fetchConversation(targetId)
      : await fetchLatestConversation();
  }
  catch {
    detail.value = null;
  }
  finally {
    loading.value = false;
  }
});
</script>

<template>
  <main class="content-page">
    <header class="page-nav">
      <RouterLink class="brand-lockup" :to="{ name: 'chat' }" aria-label="返回对话">
        <span class="brand-mark" aria-hidden="true">心</span>
        <span>心理对话协助</span>
      </RouterLink>
      <nav class="top-nav" aria-label="页面导航">
        <button type="button" class="text-link with-icon" @click="router.push({ name: 'chat' })">
          <ArrowLeftOutlined />
          返回对话
        </button>
        <RouterLink :to="{ name: 'help' }">帮助中心</RouterLink>
      </nav>
    </header>

    <section class="page-head" aria-labelledby="summary-title">
      <h1 id="summary-title">会话总结</h1>
      <p v-if="detail">{{ detail.title }}</p>
    </section>

    <section class="summary-grid" aria-label="会话统计" :aria-busy="loading">
      <article class="metric-card">
        <span>开始时间</span>
        <span class="metric-value">{{ formatDate(startedAt) }}</span>
      </article>
      <article class="metric-card">
        <span>持续时长</span>
        <span class="metric-value">{{ durationText }}</span>
      </article>
      <article class="metric-card">
        <span>消息条数</span>
        <span class="metric-value">{{ userTurns + assistantTurns }}</span>
      </article>
      <article class="metric-card">
        <span>风险等级</span>
        <span class="metric-value">{{ riskLabel }}</span>
      </article>
    </section>

    <section class="two-column">
      <article class="plain-panel">
        <h2>已梳理主题</h2>
        <p>{{ topicText }}</p>
      </article>
      <article class="plain-panel">
        <h2>会话阶段</h2>
        <p>
          {{ detail ? (detail.topic.session_status === 'ended' ? '已收束' : '进行中') : '未加载' }}
          <span v-if="detail?.topic.current_topic"> {{ detail.topic.current_topic }}</span>
        </p>
      </article>
    </section>

    <section v-if="detail?.summary_text" class="plain-panel">
      <h2>收束小结</h2>
      <p style="white-space: pre-wrap;">{{ detail.summary_text }}</p>
    </section>

    <section class="plain-panel risk-summary" :class="`is-${riskLevel || 'none'}`">
      <h2>安全提示</h2>
      <p>{{ riskCopy }}</p>
    </section>

    <section class="resource-row" aria-label="后续建议与资源">
      <article>
        <h2>后续建议</h2>
        <p>困扰持续超过两周建议线下专业评估</p>
      </article>
      <article>
        <h2>求助热线</h2>
        <p>心理援助 12356 急救 120 报警 110</p>
      </article>
      <article>
        <h2>服务边界</h2>
        <p>仅供对话整理 不构成医学诊断或处方</p>
      </article>
    </section>
  </main>
</template>
