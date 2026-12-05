import React, { createContext, useContext, useEffect, useState } from "react";
import { apiFetch, AuthSession, FilterOptions, GlobalFilters } from "../api/client";

interface AppContextValue {
  filters: GlobalFilters;
  setFilters: React.Dispatch<React.SetStateAction<GlobalFilters>>;
  selectFarmer: (farmerId: string) => void;
  filterOptions: FilterOptions | null;
  farmerIds: string[];
  auth: AuthSession | null;
  login: (username: string, password: string) => Promise<void>;
  logout: () => void;
}

const AppContext = createContext<AppContextValue | undefined>(undefined);

const STORAGE_KEY = "agriintel_auth_session";

export const AppProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [filters, setFilters] = useState<GlobalFilters>({
    district: "",
    taluka: "",
    selectedFarmerId: "",
  });
  const [filterOptions, setFilterOptions] = useState<FilterOptions | null>(null);
  const [farmerIds, setFarmerIds] = useState<string[]>([]);
  const [auth, setAuth] = useState<AuthSession | null>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? (JSON.parse(raw) as AuthSession) : null;
    } catch {
      return null;
    }
  });

  useEffect(() => {
    apiFetch<FilterOptions>("/api/v1/farmers/filters")
      .then(setFilterOptions)
      .catch(() => {});
    apiFetch<{ items: Array<{ farmer_id: string }> }>("/api/v1/farmers?page=1&page_size=250")
      .then((res) => setFarmerIds(res.items.map((i) => i.farmer_id)))
      .catch(() => {});
  }, []);

  const selectFarmer = (farmerId: string) => {
    setFilters((prev) => ({ ...prev, selectedFarmerId: farmerId }));
  };

  const login = async (username: string, password: string) => {
    const res = await apiFetch<AuthSession>("/api/v1/auth/login", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    });
    setAuth(res);
    localStorage.setItem(STORAGE_KEY, JSON.stringify(res));
  };

  const logout = () => {
    setAuth(null);
    localStorage.removeItem(STORAGE_KEY);
  };

  return (
    <AppContext.Provider
      value={{ filters, setFilters, selectFarmer, filterOptions, farmerIds, auth, login, logout }}
    >
      {children}
    </AppContext.Provider>
  );
};

export function useApp(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error("useApp must be used inside AppProvider");
  return ctx;
}
