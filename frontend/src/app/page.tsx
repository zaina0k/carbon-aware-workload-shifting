'use client';

import { useEffect, useState } from 'react';
import { LineChart } from '@/components/LineChart';
import { parseDailyCSV } from '@/lib/csvParser';

interface ChartDataPoint {
  date: string;
  'Carbon Intensity': number;
  'Carbon-Free Energy': number;
}

export default function Home() {
  const [data, setData] = useState<ChartDataPoint[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function loadData() {
      try {
        setLoading(true);
        const csvData = await parseDailyCSV();
        
        // Transform data for the chart
        const chartData: ChartDataPoint[] = csvData.map((row) => ({
          date: row.date,
          'Carbon Intensity': Math.round(row.carbonIntensity),
          'Carbon-Free Energy': Math.round(row.carbonFreeEnergy),
        }));

        setData(chartData);
      } catch (err) {
        console.error('Error loading CSV data:', err);
      } finally {
        setLoading(false);
      }
    }

    loadData();
  }, []);

  return (
    <main className="min-h-screen p-8">
      <h1 className="text-2xl font-bold mb-8">Carbon Intensity Dashboard</h1>
      <div className="w-full max-w-4xl">
        <div className="bg-white dark:bg-gray-900 rounded-lg shadow p-6">
          <h2 className="text-lg font-semibold mb-4 text-gray-900 dark:text-gray-100">
            Daily Carbon Intensity Metrics
          </h2>
          <div className="h-64">
            {loading ? (
              <div className="flex items-center justify-center h-full">
                <p className="text-gray-500">Loading data...</p>
              </div>
            ) : (
              <LineChart
                data={data}
                index="date"
                categories={['Carbon Intensity', 'Carbon-Free Energy']}
                colors={['blue', 'violet']}
                valueFormatter={(value: number) => `${Math.round(value).toLocaleString()}`}
                showLegend={true}
                showYAxis={true}
                showGridLines={true}
                startEndOnly={false}
                curveType="monotone"
              />
            )}
          </div>
        </div>
      </div>
    </main>
  );
}
