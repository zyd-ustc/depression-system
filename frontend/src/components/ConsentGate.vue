<script setup lang="ts">
import { message } from 'ant-design-vue';
import { computed, ref } from 'vue';
import { useRouter } from 'vue-router';
import { acceptConsent } from '@/api/auth';
import { useUserStore } from '@/stores';

const userStore = useUserStore();
const router = useRouter();
const checked = ref(false);
const loading = ref(false);

const visible = computed(() => userStore.isAuthed && userStore.consentRequired);

async function submit() {
  if (!checked.value) {
    message.warning('请先完成确认');
    return;
  }
  loading.value = true;
  try {
    const payload = await acceptConsent();
    userStore.setToken(payload.token);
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
  <a-modal
    :open="visible"
    width="400px"
    :footer="null"
    :closable="false"
    centered
    wrap-class-name="consent-dialog-wrap"
    aria-describedby="consent-dialog-description"
  >
    <template #title>
      <div class="dialog-head">
        <h2>知情同意</h2>
      </div>
    </template>

    <div class="modal-policy" tabindex="0" aria-label="知情同意摘要">
      <p>系统保存账号与对话记录 用于连续会话与安全监测</p>
      <p>非医疗诊断 紧急风险请立即拨打 12356 / 120 / 110</p>
      <RouterLink :to="{ name: 'privacy' }">完整隐私条款</RouterLink>
    </div>

    <a-checkbox v-model:checked="checked" class="consent-check">
      我已阅读并同意
    </a-checkbox>

    <div class="dialog-footer">
      <a-button @click="cancel">取消</a-button>
      <a-button type="primary" :loading="loading" @click="submit">
        同意并继续
      </a-button>
    </div>
  </a-modal>
</template>
