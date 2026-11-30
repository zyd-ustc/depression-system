<script setup lang="ts">
import { CheckCircleOutlined, LeftOutlined } from '@ant-design/icons-vue';
import { message } from 'ant-design-vue';
import { onMounted, ref } from 'vue';
import { useRouter } from 'vue-router';
import { acceptConsent, me } from '@/api/auth';
import { useUserStore } from '@/stores';

const router = useRouter();
const userStore = useUserStore();
const checked = ref(false);
const loading = ref(false);

onMounted(async () => {
  if (!userStore.token) {
    await router.replace({ name: 'login' });
    return;
  }
  try {
    const payload = await me();
    userStore.setAuth(payload);
    if (!payload.consent_required) {
      await router.replace({ name: 'chat' });
    }
  }
  catch {
    userStore.logout();
    await router.replace({ name: 'login' });
  }
});

async function submit() {
  if (!checked.value) {
    message.warning('请先勾选“我已阅读并同意”');
    return;
  }
  loading.value = true;
  try {
    const payload = await acceptConsent();
    userStore.setToken(payload.token);
    message.success('已完成知情同意确认');
    await router.push({ name: 'chat' });
  }
  catch (error) {
    message.error(error instanceof Error ? error.message : '确认失败');
  }
  finally {
    loading.value = false;
  }
}

async function cancel() {
  userStore.logout();
  await router.push({ name: 'login' });
}
</script>

<template>
  <main class="document-page">
    <section class="document-shell" aria-labelledby="consent-title">
      <RouterLink class="back-link" :to="{ name: 'login' }">
        <LeftOutlined />
        返回登录
      </RouterLink>

      <header class="document-head">
        <h1 id="consent-title">知情同意</h1>
        <p>支持性沟通 非医疗诊断</p>
      </header>

      <article class="policy-scroll" tabindex="0" aria-label="知情同意正文">
        <h2>服务范围</h2>
        <p>记录对话 梳理主题 在识别到风险时提供求助指引</p>
        <h2>数据使用</h2>
        <p>保存账号 会话与风险评估 用于连续对话与安全监测</p>
        <h2>隐私保护</h2>
        <p>请避免输入身份证号 住址与银行卡号等敏感信息</p>
        <h2>紧急风险</h2>
        <p>出现自伤或伤害他人冲动 请立即拨打 12356 / 120 / 110 并联系亲友</p>
        <h2>服务边界</h2>
        <p>不提供医学诊断或处方 继续使用即表示理解并接受</p>
      </article>

      <div class="consent-actions">
        <a-checkbox v-model:checked="checked">
          我已阅读并同意隐私条款
        </a-checkbox>
        <div>
          <a-button @click="cancel">取消</a-button>
          <a-button type="primary" :loading="loading" @click="submit">
            <template #icon>
              <CheckCircleOutlined />
            </template>
            同意并继续
          </a-button>
        </div>
      </div>
    </section>
  </main>
</template>
