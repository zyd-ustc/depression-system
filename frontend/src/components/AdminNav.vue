<script setup lang="ts">
import { LogoutOutlined } from '@ant-design/icons-vue';
import { useRouter } from 'vue-router';
import { useChatStore, useUserStore } from '@/stores';

const router = useRouter();
const userStore = useUserStore();
const chatStore = useChatStore();

const navItems = [
  { name: 'admin-dashboard', label: '仪表盘' },
  { name: 'admin-sessions', label: '会话监控' },
  { name: 'admin-users', label: '用户列表' },
] as const;

async function logout() {
  chatStore.clear();
  userStore.logout();
  await router.push({ name: 'login' });
}
</script>

<template>
  <header class="app-topbar admin-topbar">
    <RouterLink class="brand-lockup" :to="{ name: 'admin-dashboard' }" aria-label="后台仪表盘">
      <span class="brand-mark" aria-hidden="true">管</span>
      <span>安全管理后台</span>
    </RouterLink>
    <nav class="admin-tabs" aria-label="后台导航">
      <RouterLink
        v-for="item in navItems"
        :key="item.name"
        :to="{ name: item.name }"
        :class="{ 'is-active': $route.name === item.name }"
      >
        {{ item.label }}
      </RouterLink>
    </nav>
    <nav class="top-nav" aria-label="后台操作">
      <RouterLink :to="{ name: 'landing' }">产品页</RouterLink>
      <a-button class="nav-quiet" @click="logout">
        <template #icon>
          <LogoutOutlined />
        </template>
        退出登录
      </a-button>
    </nav>
  </header>
</template>
