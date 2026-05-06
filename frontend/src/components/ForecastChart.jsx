import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ResponsiveContainer
} from "recharts";

function ForecastChart({ data }) {

  return (

    <ResponsiveContainer
      width="100%"
      height={400}
    >

      <LineChart data={data}>

        <CartesianGrid strokeDasharray="3 3" />

        <XAxis dataKey="day" />

        <YAxis />

        <Tooltip />

        <Line
          type="monotone"
          dataKey="sales"
        />

      </LineChart>

    </ResponsiveContainer>
  );
}

export default ForecastChart;