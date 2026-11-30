<script setup lang="ts">
import { DownOutlined, SearchOutlined } from '@ant-design/icons-vue';
import { computed, ref } from 'vue';

const keyword = ref('');
const faqs = [
  {
    question: '系统可以替代心理咨询或临床诊断吗？',
    answer: '不可以。系统只提供支持性沟通、主题梳理和风险提示，不能替代医生、心理咨询师或危机干预服务。',
  },
  {
    question: '为什么需要知情同意？',
    answer: '因为系统会处理你的文字表达并记录会话状态与安全评估。知情同意用于说明数据使用范围与服务边界。',
  },
  {
    question: '登录过期怎么办？',
    answer: '登录凭证有有效期，过期后前端会自动引导重新登录，原有历史会话会在后端安全保留。',
  },
  {
    question: '看到高风险提示时该怎么做？',
    answer: '如果你或他人存在紧急危险，请立即拨打全国心理援助热线 12356、医疗急救 120 或报警电话 110，并联系身边可信任的人。',
  },
  {
    question: '如何查看之前的对话？',
    answer: '你可以在对话页左侧“历史会话”列表中点击任意历史记录切换查看，或点击“载入最近会话”。',
  },
];

const filteredFaqs = computed(() => {
  const text = keyword.value.trim();
  if (!text) return faqs;
  return faqs.filter(item => `${item.question}${item.answer}`.includes(text));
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
        <RouterLink :to="{ name: 'chat' }">返回对话</RouterLink>
        <RouterLink :to="{ name: 'about' }">关于项目</RouterLink>
      </nav>
    </header>

    <section class="page-head" aria-labelledby="help-title">
      <span class="eyebrow">Help Center</span>
      <h1 id="help-title">帮助中心</h1>
      <p>查找使用说明、隐私解释、风险提示含义与紧急求助热线。</p>
    </section>

    <label class="search-field">
      <SearchOutlined aria-hidden="true" />
      <span class="sr-only">搜索常见问题</span>
      <input v-model="keyword" type="search" placeholder="搜索问题" />
    </label>

    <section class="faq-list" aria-label="常见问题">
      <details v-for="faq in filteredFaqs" :key="faq.question">
        <summary>
          <span>{{ faq.question }}</span>
          <DownOutlined aria-hidden="true" />
        </summary>
        <div class="ans">
          <p>{{ faq.answer }}</p>
        </div>
      </details>
      <p v-if="!filteredFaqs.length" class="empty-copy">没有找到匹配的问题。</p>
    </section>
  </main>
</template>
