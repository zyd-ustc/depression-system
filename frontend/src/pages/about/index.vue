<script setup lang="ts">
const principles = [
  '双层安全校验 识别显隐性风险',
  '8 维结构梳理 每轮聚焦一个问题',
  '不作诊断与处方 随时可收束',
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
        <RouterLink :to="{ name: 'privacy' }">隐私条款</RouterLink>
      </nav>
    </header>

    <section class="page-head" aria-labelledby="about-title">
      <h1 id="about-title">关于</h1>
      <p>多轮支持对话 双层安全护栏</p>
    </section>

    <section class="two-column">
      <article class="plain-panel">
        <h2>产品定位</h2>
        <p>面向情绪低落 睡眠困扰与日常压力 分步理清近期状态</p>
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
        <h2>安全边界</h2>
        <p>不提供医学诊断 不开具处方</p>
      </article>
      <article>
        <h2>紧急支持</h2>
        <p>心理援助 12356 急救 120 报警 110</p>
      </article>
      <article>
        <h2>隐私说明</h2>
        <p>会话存于部署服务器 仅当前账号可回看</p>
      </article>
    </section>
  </main>
</template>
