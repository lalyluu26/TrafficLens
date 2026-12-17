// Session-only image and preview URL; image bytes are sent only when executing an API search.
let current: { name: string; url: string; file: File } | null = null;
export const getImageQuery = () => current;
export function setImageQuery(file?: File) {
  if (current) URL.revokeObjectURL(current.url);
  current = file
    ? { name: file.name, url: URL.createObjectURL(file), file }
    : null;
  return current;
}

export async function imageQueryBase64(name: string): Promise<string> {
  const image = current;
  if (!image || image.name !== name)
    throw new Error("Chọn lại ảnh từ máy để tìm kiếm.");
  if (image.file.size > 10 * 1024 * 1024)
    throw new Error("Chọn ảnh có kích thước tối đa 10 MB.");
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1]);
    reader.onerror = () => reject(new Error("Không đọc được ảnh đã chọn."));
    reader.readAsDataURL(image.file);
  });
}
