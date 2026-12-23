import { api } from './client';

jest.mock('@/lib/runtime-paths', () => ({
  isPagesPreview: true,
  apiUrl: (path: string) => path,
}));

it('supports local chat, citations and history without contacting the backend', async () => {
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
    const payload = { question: '洗衣机 E03', images: [] };
    const events = jest.fn();
    const reply = await api.streamChat(payload, events);
    expect(events).toHaveBeenCalled();
    expect(reply.answer).toContain('排水');
    const citation = reply.citations[0];
    expect((await api.chunks(citation.document_id!)).children[0].id).toBe(
      citation.child_ids[0],
    );
    await api.renameConversation(reply.session_id, 'preview', '测试');
    expect((await api.conversation(reply.session_id, 'preview')).title).toBe(
      '测试',
    );
    await api.deleteConversation(reply.session_id, 'preview');
    expect(
      (await api.conversations('preview')).some(
        (c) => c.id === reply.session_id,
      ),
    ).toBe(false);
    expect(
      (await api.chat({ question: '无关内容', images: [] })).citations,
    ).toHaveLength(0);
    await expect(api.createModel({})).rejects.toThrow('此操作需要连接后端');
    expect(globalThis.fetch).not.toHaveBeenCalled();
  } finally {
    globalThis.fetch = originalFetch;
  }
});
