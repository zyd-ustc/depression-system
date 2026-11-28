<script setup lang="ts">
const principles = [
  '双层混合控制：底层确定性安全护栏与上层语义评估协同，既保底线又避免机械误判。',
  '结构化梳理：按预热探索与焦点推进组织对话，支持主动或自然收束。',
  '边界透明：安全提示与系统观测后台分离，不向来访者输出临床诊断或量表推断。',
];
</script>

<template>
  <main class="content-page">
    <header class="page-nav">
      <RouterLink :to="{ name: 'chat' }">返回对话</RouterLink>
      <RouterLink :to="{ name: 'privacy' }">隐私政策</RouterLink>
    </header>

    <section class="page-head" aria-labelledby="about-title">
      <span class="eyebrow">About</span>
      <h1 id="about-title">关于心理对话协助</h1>
      <p>系统围绕心理支持对话的安全性、可控性与自然度设计，采用双层混合 Dialogue Harness 与轻量知识检索架构。</p>
    </section>

    <section class="two-column">
      <article class="plain-panel">
        <h2>项目定位</h2>
        <p>在用户经历情绪低落、睡眠困扰或现实压力时，提供温和、低负担的表达与梳理空间，并在必要时引导至专业线下资源。</p>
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
        <p>融合词句级安全护栏、LLM 语义评估器、状态机话题推进与本地 FTS5 知识检索。</p>
      </article>
      <article>
        <h2>免责声明</h2>
        <p>系统不提供医学诊断，不替代医生、心理治疗师或紧急危机干预服务。</p>
      </article>
      <article>
        <h2>紧急支持</h2>
        <p>如出现紧急自伤或自杀想法，请立即拨打全国心理援助热线 12356 或急救电话 120 / 110。</p>
      </article>
    </section>
  </main>
</template>
