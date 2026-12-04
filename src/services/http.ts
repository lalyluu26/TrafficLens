/** Public API address only. Never put a secret in a VITE_* variable. */
export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}
export async function request<T>(
  base: string,
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const response = await fetch(`${base.replace(/\/$/, "")}${path}`, {
    ...options,
    headers: {
      ...(options.body instanceof FormData
        ? {}
        : { "Content-Type": "application/json" }),
      ...options.headers,
    },
  });
  if (!response.ok) {
    // FastAPI rule violations carry the Vietnamese message in {"detail": "..."}.
    const detail = await response
      .json()
      .then((body: { detail?: unknown }) =>
        typeof body?.detail === "string" ? body.detail : "",
      )
      .catch(() => "");
    throw new ApiError(
      response.status,
      detail ||
        `FastAPI trả về lỗi ${response.status}. Kiểm tra cấu hình backend.`,
    );
  }
  return response.status === 204
    ? (undefined as T)
    : ((await response.json()) as T);
}
