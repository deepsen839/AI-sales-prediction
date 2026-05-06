import { useState } from "react";

import API from "./api";

import ForecastForm from "./components/ForecastForm";
import ForecastChart from "./components/ForecastChart";

function App() {

  const [forecast, setForecast] = useState([]);

  const [model, setModel] = useState("");

  const [loading, setLoading] = useState(false);

  const fetchForecast = async (state) => {

    try {

      setLoading(true);

      const response = await API.post(
        "/forecast",
        {
          state,
          weeks: 8
        }
      );

      setModel(response.data.model_used);

      const formattedData =
        response.data.forecast.map(
          (item, index) => ({
            day: index + 1,
            sales: Number(item.toFixed(2))
          })
        );

      setForecast(formattedData);

    } catch (error) {

      console.log(error);

      alert("Error fetching forecast");

    } finally {

      setLoading(false);
    }
  };

  return (

    <div className="container">

      <h1>
        Time Series Forecasting Dashboard
      </h1>

      <ForecastForm onSubmit={fetchForecast} />

      {loading && <p>Loading...</p>}

      {model && (
        <h2>
          Best Model: {model}
        </h2>
      )}

      {forecast.length > 0 && (
        <ForecastChart data={forecast} />
      )}

    </div>
  );
}

export default App;