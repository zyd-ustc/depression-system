<script setup lang="ts">
import { DownOutlined, SearchOutlined } from '@ant-design/icons-vue';
import { computed, ref } from 'vue';

const keyword = ref('');
const faqs = [
  {
    question: '能否替代诊疗',
    answer: '不能 仅提供支持对话与状态梳理',
  },
  {
    question: '为何需要知情同意',
    answer: '确认数据保存范围与非医疗边界',
  },
  {
    question: '登录过期怎么办',
    answer: '重新登录即可 历史会话自动保留',
  },
  {
    question: '看到高风险提示怎么办',
    answer: '联系身边亲友并拨打 12356 / 120 / 110',
  },
  {
    question: '如何查看历史对话',
    answer: '在对话页左侧历史列表点击切换',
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
        <RouterLink :to="{ name: 'about' }">关于</RouterLink>
      </nav>
    </header>

    <section class="page-head" aria-labelledby="help-title">
      <h1 id="help-title">帮助</h1>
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
      <p v-if="!filteredFaqs.length" class="empty-copy">无匹配问题</p>
    </section>
  </main>
</template>
