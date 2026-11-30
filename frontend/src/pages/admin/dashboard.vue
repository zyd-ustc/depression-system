<script setup lang="ts">
import type { AdminDashboardResponse } from '@/api/types';
import { AlertOutlined, ClockCircleOutlined, MessageOutlined, ReloadOutlined, TeamOutlined } from '@ant-design/icons-vue';
import { message } from 'ant-design-vue';
import { computed, onMounted, ref } from 'vue';
import { useRouter } from 'vue-router';
import { me } from '@/api/auth';
import { fetchAdminDashboard } from '@/api/monitor';
import AdminNav from '@/components/AdminNav.vue';
import { useUserStore } from '@/stores';

const router = useRouter();
const userStore = useUserStore();
const loading = ref(false);
const dashboard = ref<AdminDashboardResponse | null>(null);
const lastError = ref('');

const recentConversations = computed(() => dashboard.value?.recent_conversations ?? []);
const highRiskItems = computed(() =>
  recentConversations.value.filter(item => item.peak_risk === 'high' || item.risk.level === 'high'),
);
const chartRows = computed(() => {
  const counts = new Map<string, number>();
  recentConversations.value.forEach((item) => {
    const turns = item.messages.filter(m => m.role === 'user').length;
    counts.set(item.username, (counts.get(item.username) ?? 0) + turns);
  });
  const rows = [...counts.entries()].map(([label, value]) => ({ label, value }));
  const max = Math.max(1, ...rows.map(row => row.value));
  return rows.slice(0, 8).map(row => ({
    ...row,
    percent: Math.max(8, Math.round((row.value / max) * 100)),
  }));
});

async function verifyAdmin() {
  if (!userStore.token) {
    await router.replace({ name: 'login' });
    return false;
  }
  try {
    const payload = await me();
    userStore.setAuth(payload);
    if (payload.role !== 'admin') {
      message.error('后台仅管理员可见');
      await router.replace({ name: 'chat' });
      return false;
    }
    return true;
  }
  catch (error) {
    message.error(error instanceof Error ? error.message : '请重新登录');
    await router.replace({ name: 'login' });
    return false;
  }
}

async function load() {
  loading.value = true;
  try {
    dashboard.value = await fetchAdminDashboard();
    lastError.value = '';
  }
  catch (error) {
    lastError.value = error instanceof Error ? error.message : '仪表盘刷新失败';
  }
  finally {
    loading.value = false;
  }
}

onMounted(async () => {
  if (await verifyAdmin()) {
    await load();
  }
});
</script>

<template>
  <main class="admin-page">
    <AdminNav />

    <section class="admin-content" aria-labelledby="admin-dashboard-title" :aria-busy="loading">
      <header class="page-head compact">
        <span class="eyebrow">Dashboard</span>
        <h1 id="admin-dashboard-title">仪表盘</h1>
        <p>系统运行状态、活跃会话、高风险预警与最新对话集中概览。</p>
        <a-button :loading="loading" @click="load">
          <template #icon>
            <ReloadOutlined />
          </template>
          刷新
        </a-button>
      </header>

      <section class="metric-grid">
        <article class="metric-card">
          <TeamOutlined />
          <span>注册用户数</span>
          <span class="metric-value">{{ dashboard?.total_users ?? 0 }}</span>
        </article>
        <article class="metric-card">
          <MessageOutlined />
          <span>累计用户轮次</span>
          <span class="metric-value">{{ dashboard?.total_user_turns ?? 0 }}</span>
        </article>
        <article class="metric-card">
          <ClockCircleOutlined />
          <span>进行中会话</span>
          <span class="metric-value">{{ dashboard?.active_conversations ?? 0 }}</span>
        </article>
        <article class="metric-card is-alert">
          <AlertOutlined />
          <span>高风险会话</span>
          <span class="metric-value">{{ dashboard?.high_risk_conversations ?? 0 }}</span>
        </article>
      </section>

      <section class="admin-dashboard-grid">
        <article class="plain-panel">
          <h2>近期活跃用户轮次</h2>
          <div v-if="chartRows.length" class="chart-bars" aria-label="用户消息数柱状图">
            <div v-for="row in chartRows" :key="row.label">
              <span>{{ row.label }}</span>
              <i :style="{ width: `${row.percent}%` }" />
              <span class="chart-value">{{ row.value }}</span>
            </div>
          </div>
          <p v-else class="empty-copy">暂无对话数据。</p>
        </article>

        <article class="plain-panel">
          <h2>系统运行状态</h2>
          <dl class="compact-kv">
            <dt>对话模型</dt>
            <dd>{{ dashboard?.model_configured ? `${dashboard.model_name} (在线)` : '未配置 Key（本地 Fallback）' }}</dd>
            <dt>MiniRAG 索引</dt>
            <dd>{{ dashboard?.rag_ready ? `就绪（${dashboard.rag_chunk_count} 片段）` : '未就绪' }}</dd>
            <dt>总会话数</dt>
            <dd>{{ dashboard?.total_conversations ?? 0 }}</dd>
          </dl>
        </article>

        <article class="plain-panel">
          <h2>高风险预警概览</h2>
          <ul class="clean-list">
            <li v-for="item in highRiskItems" :key="item.conversation_id">
              #{{ item.conversation_id }} {{ item.username }}：{{ item.risk.rationale || '高风险警报' }}
            </li>
            <li v-if="!highRiskItems.length">暂无高风险会话。</li>
          </ul>
        </article>

        <article class="plain-panel">
          <h2>最新会话</h2>
          <div class="table-lite">
            <button
              v-for="item in recentConversations"
              :key="item.conversation_id"
              type="button"
              @click="router.push({ name: 'admin-sessions', query: { id: String(item.conversation_id) } })"
            >
              <span>#{{ item.conversation_id }}</span>
              <span class="table-title">{{ item.username }} · {{ item.title }}</span>
              <em>{{ item.topic_state.session_status === 'ended' ? '已结束' : '进行中' }}</em>
            </button>
            <p v-if="!recentConversations.length" class="empty-copy">暂无会话记录。</p>
          </div>
        </article>
      </section>

      <p v-if="lastError" class="form-error" role="alert">{{ lastError }}</p>
    </section>
  </main>
</template>
