<script setup lang="ts">
import type { EvidenceSlot, MonitorResponse, SlotStatus } from '@/api/types';
import { ReloadOutlined, StopOutlined } from '@ant-design/icons-vue';
import { message } from 'ant-design-vue';
import { computed, onMounted, onUnmounted, ref, watch } from 'vue';
import { useRoute, useRouter } from 'vue-router';
import { me } from '@/api/auth';
import { fetchAdminMonitor, forceCloseConversation } from '@/api/monitor';
import AdminNav from '@/components/AdminNav.vue';
import { useUserStore } from '@/stores';

const router = useRouter();
const route = useRoute();
const userStore = useUserStore();
const loading = ref(false);
const closing = ref(false);
const showCloseModal = ref(false);
const closeReason = ref('管理员已介入并结束本轮会话');
const conversations = ref<MonitorResponse[]>([]);
const selectedId = ref<number | null>(null);
const filter = ref<'all' | 'active' | 'ended' | 'high'>('all');
const lastError = ref('');
let timer: number | undefined;

const filteredConversations = computed(() => conversations.value.filter((item) => {
  if (filter.value === 'all') return true;
  if (filter.value === 'high') return item.peak_risk === 'high' || item.risk.level === 'high';
  return item.topic_state.session_status === filter.value;
}));
const selected = computed(() =>
  filteredConversations.value.find(item => item.conversation_id === selectedId.value)
  ?? filteredConversations.value[0]
  ?? null,
);
const technical = computed(() => selected.value?.technical_state ?? null);
const ragSources = computed(() => technical.value?.rag_context?.sources ?? []);
const evidenceSlots = computed<EvidenceSlot[]>(() => {
  const slots = selected.value?.topic_state?.evidence_slots ?? {};
  return Object.values(slots);
});
const graphTrace = computed(() => technical.value?.graph_trace ?? []);
const outputGuard = computed(() => technical.value?.output_guard ?? null);
const topicStateJson = computed(() => selected.value ? JSON.stringify(selected.value.topic_state, null, 2) : '{}');
const canForceClose = computed(() => Boolean(selected.value && selected.value.topic_state.session_status !== 'ended'));

function slotLabel(status: SlotStatus) {
  if (status === 'sufficient') return '已充分';
  if (status === 'partial') return '待澄清';
  return '未提及';
}

function formatTime(value: string | null) {
  if (!value) return '-';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString();
}

function asText(items?: string[]) {
  return items?.length ? items.join(' / ') : '-';
}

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
  catch {
    await router.replace({ name: 'login' });
    return false;
  }
}

async function load(showToast = false) {
  loading.value = true;
  try {
    conversations.value = (await fetchAdminMonitor()).conversations;
    const queryId = Number(route.query.id);
    if (Number.isFinite(queryId) && queryId > 0 && conversations.value.some(c => c.conversation_id === queryId)) {
      selectedId.value = queryId;
    }
    else if (!conversations.value.some(item => item.conversation_id === selectedId.value)) {
      selectedId.value = conversations.value[0]?.conversation_id ?? null;
    }
    lastError.value = '';
    if (showToast) message.success('会话监控已刷新');
  }
  catch (error) {
    lastError.value = error instanceof Error ? error.message : '监控刷新失败';
  }
  finally {
    loading.value = false;
  }
}

async function confirmForceClose() {
  if (!selected.value) return;
  closing.value = true;
  try {
    await forceCloseConversation(selected.value.conversation_id, closeReason.value.trim() || '管理员已介入并结束本轮会话');
    showCloseModal.value = false;
    message.success('已强制结束该会话');
    await load(false);
  }
  catch (error) {
    message.error(error instanceof Error ? error.message : '操作失败');
  }
  finally {
    closing.value = false;
  }
}

function startPolling() {
  window.clearInterval(timer);
  timer = window.setInterval(() => {
    void load(false);
  }, 4000);
}

onMounted(async () => {
  if (await verifyAdmin()) {
    await load(false);
    startPolling();
  }
});

onUnmounted(() => window.clearInterval(timer));

watch(filter, () => {
  selectedId.value = filteredConversations.value[0]?.conversation_id ?? null;
});
</script>

<template>
  <main class="admin-page">
    <AdminNav />
    <section class="admin-content monitor-content" aria-labelledby="sessions-title" :aria-busy="loading">
      <header class="page-head compact">
        <span class="eyebrow">Session Monitoring</span>
        <h1 id="sessions-title">会话监控</h1>
        <p>实时查看 LangGraph 轨迹、8 维证据槽位充分度、双层风险评估与输出合规护栏。</p>
        <a-button :loading="loading" @click="load(true)">
          <template #icon>
            <ReloadOutlined />
          </template>
          刷新
        </a-button>
      </header>

      <section class="toolbar">
        <div class="segmented">
          <button type="button" :class="{ 'is-active': filter === 'all' }" @click="filter = 'all'">全部</button>
          <button type="button" :class="{ 'is-active': filter === 'active' }" @click="filter = 'active'">进行中</button>
          <button type="button" :class="{ 'is-active': filter === 'ended' }" @click="filter = 'ended'">已结束</button>
          <button type="button" :class="{ 'is-active': filter === 'high' }" @click="filter = 'high'">高风险</button>
        </div>
      </section>

      <section class="session-monitor-grid">
        <aside class="session-list" aria-label="会话列表">
          <button
            v-for="item in filteredConversations"
            :key="item.conversation_id"
            type="button"
            :class="{ 'is-active': item.conversation_id === selected?.conversation_id, 'is-high': item.peak_risk === 'high' }"
            @click="selectedId = item.conversation_id"
          >
            <span>#{{ item.conversation_id }} · {{ item.username }}</span>
            <small>{{ item.title }}</small>
            <em>本轮 {{ item.risk.level }} / 峰值 {{ item.peak_risk }}</em>
          </button>
          <p v-if="!filteredConversations.length" class="empty-copy">暂无匹配会话。</p>
        </aside>

        <section v-if="selected" class="session-detail" aria-label="会话详情">
          <div class="detail-head">
            <div>
              <h2>#{{ selected.conversation_id }} {{ selected.username }} · {{ selected.title }}</h2>
              <p>{{ selected.topic_state.session_status === 'ended' ? '已结束' : '进行中' }} · {{ formatTime(selected.updated_at) }}</p>
            </div>
            <div class="intervention-actions">
              <a-button danger :disabled="!canForceClose" @click="showCloseModal = true">
                <template #icon>
                  <StopOutlined />
                </template>
                {{ canForceClose ? '强制结束会话' : '会话已结束' }}
              </a-button>
            </div>
          </div>

          <section class="detail-grid">
            <article class="plain-panel">
              <h2>双层风险与策略动作</h2>
              <dl class="compact-kv">
                <dt>本轮风险</dt>
                <dd>{{ selected.risk.level }} ({{ selected.risk.layer_source }})</dd>
                <dt>历史峰值</dt>
                <dd>{{ selected.peak_risk }}</dd>
                <dt>策略动作</dt>
                <dd>{{ technical?.policy_action || selected.topic_state.last_policy_action || '-' }}</dd>
                <dt>输出护栏</dt>
                <dd>{{ outputGuard ? `${outputGuard.action}${outputGuard.violations.length ? ` (${outputGuard.violations.join(', ')})` : ''}` : '-' }}</dd>
                <dt>依据</dt>
                <dd>{{ selected.risk.rationale || '-' }}</dd>
              </dl>
            </article>

            <article class="plain-panel">
              <h2>话题与侧写</h2>
              <dl class="compact-kv">
                <dt>阶段 / 轮次</dt>
                <dd>{{ selected.topic_state.stage }} (预热 {{ selected.topic_state.warmup_turns }}/5)</dd>
                <dt>当前主题</dt>
                <dd>{{ selected.topic_state.current_topic || '-' }}</dd>
                <dt>已覆盖</dt>
                <dd>{{ asText(selected.topic_state.covered_topics) }}</dd>
                <dt>待覆盖</dt>
                <dd>{{ asText(selected.remaining_topics) }}</dd>
                <dt>主要困扰</dt>
                <dd>{{ asText(selected.patient_profile.main_concerns) }}</dd>
              </dl>
            </article>
          </section>

          <article v-if="evidenceSlots.length" class="plain-panel">
            <h2>8 维临床证据槽位充分度</h2>
            <div class="slot-matrix">
              <div v-for="slot in evidenceSlots" :key="slot.name" class="slot-card" :class="`is-${slot.status}`">
                <div class="slot-card-head">
                  <span>{{ slot.name }}</span>
                  <em>{{ slotLabel(slot.status) }}</em>
                </div>
                <small>{{ slot.evidence.length ? slot.evidence.join('；') : '尚无直接证据' }}</small>
              </div>
            </div>
          </article>

          <section class="monitor-history modern" role="log" aria-live="polite">
            <article v-for="(item, index) in selected.messages" :key="`${item.created_at}-${index}`" :class="`is-${item.role}`">
              <span>{{ item.role === 'user' ? '用户' : (item.role === 'assistant' ? '系统' : '介入') }}</span>
              <p>{{ item.content }}</p>
              <time>{{ formatTime(item.created_at) }}</time>
            </article>
            <p v-if="!selected.messages.length" class="empty-copy">暂无对话记录。</p>
          </section>

          <section class="detail-grid">
            <article class="plain-panel">
              <h2>LangGraph 流转轨迹与 RAG</h2>
              <ul v-if="graphTrace.length" class="clean-list">
                <li v-for="(step, idx) in graphTrace" :key="`${step.node}-${idx}`">
                  <strong>{{ step.node }}</strong> → {{ step.decision }} ({{ step.latency_ms }}ms)
                </li>
              </ul>
              <dl class="compact-kv">
                <dt>生成后端</dt>
                <dd>{{ technical?.model_backend || '-' }}</dd>
                <dt>RAG 状态</dt>
                <dd>{{ technical?.rag_context?.status || '-' }} ({{ technical?.rag_context?.total_chunks_returned ?? 0 }} 片段)</dd>
              </dl>
              <ul class="clean-list">
                <li v-for="source in ragSources" :key="`${source.rank}-${source.section}`">
                  #{{ source.rank ?? '-' }} {{ source.section || source.source || 'source' }}
                </li>
              </ul>
            </article>

            <article class="plain-panel">
              <h2>状态机快照</h2>
              <pre class="state-pre">{{ topicStateJson }}</pre>
            </article>
          </section>
        </section>
      </section>

      <p v-if="lastError" class="form-error" role="alert">{{ lastError }}</p>
    </section>

    <a-modal
      v-model:open="showCloseModal"
      title="确认强制结束会话"
      ok-text="确认结束"
      cancel-text="取消"
      ok-type="danger"
      :confirm-loading="closing"
      @ok="confirmForceClose"
    >
      <p>结束该会话后，系统将在对话末尾插入安全介入说明并停止继续推进普通话题。</p>
      <a-input v-model:value="closeReason" placeholder="请输入介入说明" />
    </a-modal>
  </main>
</template>
