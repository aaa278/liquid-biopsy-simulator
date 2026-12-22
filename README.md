OncoTrace: Liquid Biopsy Simulator

An interactive web app that simulates how blood-based cancer tests (like Galleri) detect circulating tumor DNA (ctDNA) and trace which organ a tumor started in.
Live Demo: https://liquid-biopsy-simulator-oncotrace-liquid-biopsy.streamlit.app/

What you can do in the app

• Simulate a blood draw: Blend healthy cell-free DNA with Lung or Colon tumor DNA from 0% up to 20%, or test patient stage presets.
• View 3D stages & AI predictions: Rotate a 3D Lung or Colon model as the tumor grows, and see how a Random Forest model predicts cancer presence and tissue of origin.
• See the lab process & cost: Play through a step-by-step animation of DNA methylation and bisulfite sequencing, and break down why real tests cost around $800–$950.

Why I built it

Stage I tumors usually shed less than 1% of the DNA floating in a patient's bloodstream. Sliding the tumor fraction down to 0.5% in the simulator shows how healthy background DNA drowns out the tumor signal—the exact bottleneck researchers are trying to solve in early cancer detection.
Built with: Python, Streamlit, scikit-learn, Plotly, pandas
