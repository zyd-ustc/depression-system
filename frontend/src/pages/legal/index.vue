<template>
  <main class="document-page">
    <section class="document-shell" aria-labelledby="legal-title">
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

      <header class="document-head">
        <h1 id="legal-title">隐私条款</h1>
      </header>

      <article class="policy-scroll is-long" tabindex="0">
        <h2>数据收集</h2>
        <p>保存用户名 会话文本 风险评估与必要运行日志</p>
        <h2>数据用途</h2>
        <p>用于身份识别 连续会话 风险提示与安全监控</p>
        <h2>安全措施</h2>
        <p>采用访问控制与最小权限 请勿提交非必要敏感证件或金融信息</p>
        <h2>用户权利</h2>
        <p>可联系部署管理员查看 导出或删除个人数据</p>
        <h2>服务边界</h2>
        <p>不提供医学诊断 处方或紧急危机干预 紧急风险请拨打 12356 / 120 / 110</p>
        <h2>账号安全</h2>
        <p>请妥善保管账号 登录过期后重新登录即可恢复历史会话</p>
      </article>

      <div class="document-actions">
        <RouterLink :to="{ name: 'consent' }">知情同意</RouterLink>
        <RouterLink :to="{ name: 'chat' }">返回对话</RouterLink>
      </div>
    </section>
  </main>
</template>
