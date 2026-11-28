import type {
  AdminCloseResponse,
  AdminDashboardResponse,
  AdminMonitorResponse,
  AdminUsersResponse,
} from './types';
import { apiRequest } from './client';

export function fetchAdminDashboard() {
  return apiRequest<AdminDashboardResponse>('/api/admin/dashboard');
}

export function fetchAdminMonitor() {
  return apiRequest<AdminMonitorResponse>('/api/admin/monitor');
}

export function fetchAdminUsers() {
  return apiRequest<AdminUsersResponse>('/api/admin/users');
}

export function forceCloseConversation(conversationId: number, reason = '管理员已介入并结束本轮会话') {
  return apiRequest<AdminCloseResponse>(`/api/admin/conversations/${conversationId}/close`, {
    method: 'POST',
    body: JSON.stringify({ reason }),
  });
}
