// Session-only object URL; never persisted or presented as an AI analysis.
let current: { name: string; url: string } | null = null;
export const getImageQuery = () => current;
export function setImageQuery(file?: File) {
  if (current) URL.revokeObjectURL(current.url);
  current = file ? { name: file.name, url: URL.createObjectURL(file) } : null;
  return current;
}
