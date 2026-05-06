import { useState } from "react";

function ForecastForm({ onSubmit }) {

  const [state, setState] = useState("");

  const handleSubmit = (e) => {

    e.preventDefault();

    if (!state) {

      alert("Please enter state");

      return;
    }

    onSubmit(state);
  };

  return (

    <form onSubmit={handleSubmit}>

      <input
        type="text"
        placeholder="Enter State"
        value={state}
        onChange={(e) => setState(e.target.value)}
      />

      <button type="submit">
        Forecast
      </button>

    </form>
  );
}

export default ForecastForm;