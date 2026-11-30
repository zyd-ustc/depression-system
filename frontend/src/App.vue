<script setup lang="ts">
import zhCN from 'ant-design-vue/es/locale/zh_CN';

const theme = {
  token: {
    colorPrimary: '#0071e3',
    colorInfo: '#0071e3',
    colorSuccess: '#0f7a5a',
    colorWarning: '#8a5200',
    colorError: '#c22a1f',
    colorText: '#1d1d1f',
    colorTextSecondary: '#6e6e73',
    colorBorder: '#e6e6eb',
    colorBorderSecondary: '#efeff2',
    colorBgLayout: '#ffffff',
    colorBgContainer: '#ffffff',
    colorFillSecondary: '#f5f5f7',
    colorFillTertiary: '#f5f5f7',
    borderRadius: 12,
    borderRadiusLG: 20,
    borderRadiusSM: 8,
    controlHeight: 42,
    controlHeightLG: 46,
    fontSize: 14,
    fontFamily: '-apple-system, BlinkMacSystemFont, "SF Pro Text", Inter, ui-sans-serif, system-ui, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif',
    boxShadow: '0 0 0 1px rgba(0,0,0,.04), 0 18px 50px rgba(0,0,0,.12)',
    boxShadowSecondary: '0 0 0 1px rgba(0,0,0,.04), 0 18px 50px rgba(0,0,0,.12)',
  },
  components: {
    Button: {
      borderRadius: 100,
      controlHeight: 42,
      controlHeightLG: 46,
      fontWeight: 500,
      defaultShadow: 'none',
      primaryShadow: 'none',
      dangerShadow: 'none',
      paddingInline: 18,
    },
    Input: {
      borderRadius: 12,
      controlHeight: 44,
      paddingInline: 14,
      activeShadow: '0 0 0 3px rgba(0,113,227,.14)',
    },
    Modal: {
      borderRadiusLG: 24,
      paddingContentHorizontalLG: 26,
      titleFontSize: 22,
    },
    Checkbox: {
      borderRadiusSM: 5,
      controlInteractiveSize: 18,
    },
    Message: {
      borderRadiusLG: 100,
    },
  },
};
</script>

<template>
  <a-config-provider :locale="zhCN" :theme="theme">
    <router-view />
  </a-config-provider>
</template>