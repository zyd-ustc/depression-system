<script setup lang="ts">
const principles = [
  '前置规则层与上下文语义层共同校验风险，识别显式自伤和隐喻风险，同时避免否定语句和既往病史误报。',
  '对话围绕 8 个常见临床维度记录细节，优先跟随来访者当前主诉，支持用户主动结束或达标自动收束。',
  '用户界面只展示对话内容、安全提示卡和状态小结，不输出医学诊断结论或临床量表评分。',
];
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
        <RouterLink :to="{ name: 'privacy' }">隐私政策</RouterLink>
      </nav>
    </header>

    <section class="page-head" aria-labelledby="about-title">
      <span class="eyebrow">About</span>
      <h1 id="about-title">关于心理对话协助</h1>
      <p>系统采用双层安全校验、状态机节奏控制和本地 FTS5 知识检索，用于支持性心理沟通与个人状态梳理。</p>
    </section>

    <section class="two-column">
      <article class="plain-panel">
        <h2>项目定位</h2>
        <p>面向情绪低落、睡眠困扰和日常压力人群，帮助用户分步理清近期状态并在需要时连接线下专业资源。</p>
      </article>
      <article class="plain-panel">
        <h2>设计原则</h2>
        <ul class="clean-list">
          <li v-for="item in principles" :key="item">{{ item }}</li>
        </ul>
      </article>
    </section>

    <section class="resource-row">
      <article>
        <h2>核心机制</h2>
        <p>结合规则风险识别、大模型语义评估、8 维状态跟踪、本地 MiniRAG 知识检索和输出合规复检。</p>
      </article>
      <article>
        <h2>免责声明</h2>
        <p>系统不提供医学诊断，不替代精神科医生、心理治疗师或紧急危机干预服务。</p>
      </article>
      <article>
        <h2>紧急支持</h2>
        <p>如出现自伤或自杀想法，请立即拨打全国心理援助热线 12356 或急救电话 120、110。</p>
      </article>
    </section>
  </main>
</template>
