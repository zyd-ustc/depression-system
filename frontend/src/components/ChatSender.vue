<script setup lang="ts">
import { SendOutlined } from '@ant-design/icons-vue';
import { ref } from 'vue';

const props = defineProps<{
  loading?: boolean;
  ended?: boolean;
}>();

const emit = defineEmits<{
  submit: [message: string];
}>();

const value = ref('');
const inputRef = ref<{ focus?: () => void } | null>(null);

function setValue(text: string) {
  value.value = text;
  inputRef.value?.focus?.();
}

defineExpose({ setValue });

function submit() {
  if (props.loading) {
    return;
  }
  const message = value.value.trim();
  if (!message) {
    return;
  }
  value.value = '';
  emit('submit', message);
}
</script>

<template>
  <form class="sender" aria-label="发送心理对话消息" @submit.prevent="submit">
    <a-textarea
      id="conversation-input"
      ref="inputRef"
      v-model:value="value"
      class="sender-input"
      :auto-size="{ minRows: 2, maxRows: 6 }"
      :placeholder="ended ? '本轮已收束，如需补充或需要紧急支持可继续输入，或点击左侧开始新会话' : '输入你想聊的困扰或问题'"
      aria-describedby="sender-help"
      @keydown.meta.enter.prevent="submit"
      @keydown.ctrl.enter.prevent="submit"
    />
    <div class="sender-tools" aria-label="消息发送">
      <a-button type="primary" shape="circle" html-type="submit" :loading="loading" aria-label="发送消息">
        <template #icon>
          <SendOutlined />
        </template>
      </a-button>
    </div>
    <p id="sender-help" class="sr-only">输入消息后按发送按钮提交，也可以使用 Control 加 Enter 或 Command 加 Enter。</p>
  </form>
</template>
