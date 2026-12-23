import { api } from './client';

jest.mock('@/lib/runtime-paths', () => ({
  isPagesPreview: true,
  apiUrl: (path: string) => path,
}));

it('serves a consistent read-only Pages preview without contacting the backend', async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = jest.fn();
  try {
    expect((await api.readiness()).status).toBe('preview');
    expect((await api.capabilities()).agent_count).toBe(
      (await api.agents()).length,
    );
    const [dataset] = await api.datasets();
    expect(await api.documents(dataset.id)).toHaveLength(
      dataset.document_count,
    );
    const [chat] = await api.conversations('preview');
    const detail = await api.conversation(chat.id, 'preview');
    expect(detail.turns[0].request_id).toBe(
      (await api.traces('preview'))[0].request_id,
    );
    const payload = { question: 'test', images: [] };
    await expect(api.chat(payload)).rejects.toThrow('只读预览');
    await expect(api.streamChat(payload, jest.fn())).rejects.toThrow(
      '只读预览',
    );
    expect(globalThis.fetch).not.toHaveBeenCalled();
  } finally {
    globalThis.fetch = originalFetch;
  }
});
