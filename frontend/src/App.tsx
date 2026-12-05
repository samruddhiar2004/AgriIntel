import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { AppProvider } from "./context/AppContext";
import { AdminPage } from "./pages/AdminPage";
import { CausalPage } from "./pages/CausalPage";
import { CropIntelPage } from "./pages/CropIntelPage";
import { DashboardPage } from "./pages/DashboardPage";
import { FarmerDirectoryPage } from "./pages/FarmerDirectoryPage";
import { FarmerIntelPage } from "./pages/FarmerIntelPage";
import { ModelPerformancePage } from "./pages/ModelPerformancePage";
import { PredictivePage } from "./pages/PredictivePage";
import { RecommendationsPage } from "./pages/RecommendationsPage";
import { ReportsPage } from "./pages/ReportsPage";

export const App: React.FC = () => {
  return (
    <BrowserRouter>
      <AppProvider>
        <Layout>
          <Routes>
            <Route path="/" element={<DashboardPage />} />
            <Route path="/predictive" element={<PredictivePage />} />
            <Route path="/causal" element={<CausalPage />} />
            <Route path="/farmer-intel" element={<FarmerIntelPage />} />
            <Route path="/crop-intel" element={<CropIntelPage />} />
            <Route path="/recommendations" element={<RecommendationsPage />} />
            <Route path="/directory" element={<FarmerDirectoryPage />} />
            <Route path="/reports" element={<ReportsPage />} />
            <Route path="/model-performance" element={<ModelPerformancePage />} />
            <Route path="/admin" element={<AdminPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Layout>
      </AppProvider>
    </BrowserRouter>
  );
};

export default App;
