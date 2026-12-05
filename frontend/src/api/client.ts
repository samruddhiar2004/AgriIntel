const BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export async function apiFetch<T>(
  path: string,
  options: RequestInit & { token?: string | null } = {}
): Promise<T> {
  const headers = new Headers(options.headers);
  headers.set("Content-Type", "application/json");
  if (options.token) {
    headers.set("Authorization", `Bearer ${options.token}`);
  }
  const resp = await fetch(`${BASE_URL}${path}`, {
    ...options,
    headers,
  });
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    try {
      const body = await resp.json();
      msg = body?.detail || body?.error?.message || msg;
    } catch {
      // ignore json parse errors
    }
    throw new ApiError(resp.status, msg);
  }
  return resp.json() as Promise<T>;
}

export interface AuthSession {
  access_token: string;
  username: string;
  full_name: string;
  role: string;
}

export interface GlobalFilters {
  district: string;
  taluka: string;
  selectedFarmerId: string;
}

export interface FilterOptions {
  districts: string[];
  talukas: string[];
  sugar_factories: string[];
  growth_stages: string[];
  date_min: string;
  date_max: string;
  crops: string[];
}
