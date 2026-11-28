<script setup lang="ts">
import type { AdminUserItem } from '@/api/types';
import { ReloadOutlined, SearchOutlined } from '@ant-design/icons-vue';
import { message } from 'ant-design-vue';
import { computed, onMounted, ref } from 'vue';
import { useRouter } from 'vue-router';
import { me } from '@/api/auth';
import { fetchAdminUsers } from '@/api/monitor';
import AdminNav from '@/components/AdminNav.vue';
import { useUserStore } from '@/stores';

const router = useRouter();
const userStore = useUserStore();
const loading = ref(false);
const users = ref<AdminUserItem[]>([]);
const keyword = ref('');
const consentFilter = ref<'all' | 'consented' | 'pending'>('all');
const page = ref(1);
const pageSize = 10;

const filteredRows = computed(() => users.value.filter((row) => {
  const kw = keyword.value.trim().toLowerCase();
  const matchesKeyword = !kw || `${row.id} ${row.username}`.toLowerCase().includes(kw);
  const consented = Boolean(row.consent_at);
  const matchesConsent = consentFilter.value === 'all'
    || (consentFilter.value === 'consented' && consented)
    || (consentFilter.value === 'pending' && !consented);
  return matchesKeyword && matchesConsent;
}));
const pagedRows = computed(() => filteredRows.value.slice((page.value - 1) * pageSize, page.value * pageSize));
const totalPages = computed(() => Math.max(1, Math.ceil(filteredRows.value.length / pageSize)));

function formatTime(value: string | null) {
  if (!value) return '-';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString();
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

async function load() {
  loading.value = true;
  try {
    users.value = (await fetchAdminUsers()).users;
  }
  catch (error) {
    message.error(error instanceof Error ? error.message : '加载用户列表失败');
  }
  finally {
    loading.value = false;
  }
}

onMounted(async () => {
  if (await verifyAdmin()) await load();
});
</script>

<template>
  <main class="admin-page">
    <AdminNav />
    <section class="admin-content" aria-labelledby="users-title" :aria-busy="loading">
      <header class="page-head compact">
        <span class="eyebrow">Users</span>
        <h1 id="users-title">用户列表（只读）</h1>
        <p>查看注册用户、知情同意签署状态、会话数量与最近活跃时间。</p>
      </header>

      <section class="toolbar" aria-label="用户筛选工具">
        <label class="search-field">
          <SearchOutlined />
          <input v-model="keyword" type="search" placeholder="搜索用户 ID 或用户名" />
        </label>
        <div class="segmented">
          <button type="button" :class="{ 'is-active': consentFilter === 'all' }" @click="consentFilter = 'all'">全部</button>
          <button type="button" :class="{ 'is-active': consentFilter === 'consented' }" @click="consentFilter = 'consented'">已签署同意</button>
          <button type="button" :class="{ 'is-active': consentFilter === 'pending' }" @click="consentFilter = 'pending'">未签署</button>
        </div>
        <a-button :loading="loading" @click="load">
          <template #icon>
            <ReloadOutlined />
          </template>
          刷新
        </a-button>
      </section>

      <div class="data-table users-readonly-table" role="table" aria-label="用户列表">
        <div class="table-head" role="row">
          <span role="columnheader">用户 ID</span>
          <span role="columnheader">用户名</span>
          <span role="columnheader">注册时间</span>
          <span role="columnheader">知情同意</span>
          <span role="columnheader">会话数</span>
          <span role="columnheader">最近活跃</span>
        </div>
        <div v-for="row in pagedRows" :key="row.id" class="table-row" role="row">
          <span>#{{ row.id }}</span>
          <span class="table-name">{{ row.username }}</span>
          <span>{{ formatTime(row.created_at) }}</span>
          <em>{{ row.consent_version ? `${row.consent_version} 已同意` : '待确认' }}</em>
          <span>{{ row.session_count }}</span>
          <span>{{ formatTime(row.last_active_at) }}</span>
        </div>
        <p v-if="!pagedRows.length" class="empty-copy">暂无匹配用户。</p>
      </div>

      <footer class="pagination-lite" aria-label="分页">
        <button type="button" :disabled="page <= 1" @click="page -= 1">上一页</button>
        <span>{{ page }} / {{ totalPages }}</span>
        <button type="button" :disabled="page >= totalPages" @click="page += 1">下一页</button>
      </footer>
    </section>
  </main>
</template>
