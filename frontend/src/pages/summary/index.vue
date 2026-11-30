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
  return detail.value?.topic.current_topic || '尚未形成稳定主题';
});
const riskLevel = computed(() => detail.value?.risk.level ?? null);
const riskLabel = computed(() => {
  if (riskLevel.value === 'high') return '高风险';
  if (riskLevel.value === 'medium') return '中风险';
  if (riskLevel.value === 'low') return '低风险';
  return '未评估';
});
const riskCopy = computed(() => {
  if (riskLevel.value === 'high') return '当前会话存在高风险信号，建议立即联系身边可信任的亲友，并拨打全国心理援助热线 12356 或急救电话 120、110。';
  if (riskLevel.value === 'medium') return '当前会话存在中风险信号，建议持续留意情绪和睡眠变化，必要时拨打 12356 或预约线下心理与精神科评估。';
  if (riskLevel.value === 'low') return '当前会话处于低风险水平，可保持日常作息记录，按自身节奏继续梳理。';
  return '暂无会话记录，完成对话后可在这里回看整理结果。';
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
      <span class="eyebrow">Session Summary</span>
      <h1 id="summary-title">会话总结</h1>
      <p>{{ detail ? `当前会话：#${detail.id} ${detail.title}` : '对本轮会话的主题、状态和后续求助资源进行整理。' }}</p>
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
          {{ detail ? (detail.topic.session_status === 'ended' ? '已收束' : '进行中') : '未加载会话' }}
          <span v-if="detail?.topic.current_topic"> · 当前焦点：{{ detail.topic.current_topic }}</span>
        </p>
      </article>
    </section>

    <section v-if="detail?.summary_text" class="plain-panel">
      <h2>本轮收束小结</h2>
      <p style="white-space: pre-wrap;">{{ detail.summary_text }}</p>
    </section>

    <section class="plain-panel risk-summary" :class="`is-${riskLevel || 'none'}`">
      <h2>安全与边界提示</h2>
      <p>{{ riskCopy }}</p>
    </section>

    <section class="resource-row" aria-label="后续建议与资源">
      <article>
        <h2>后续建议</h2>
        <p>继续记录睡眠、精力与情绪波动。若困扰持续超过两周或明显影响生活，请寻求专业评估。</p>
      </article>
      <article>
        <h2>求助热线</h2>
        <p>全国统一心理援助热线 12356。遇紧急生命安全风险请立即拨打医疗急救 120 或报警电话 110。</p>
      </article>
      <article>
        <h2>免责声明</h2>
        <p>本总结仅基于对话内容整理，不构成医学诊断、临床量表评分或治疗处方。</p>
      </article>
    </section>
  </main>
</template>
