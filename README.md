## Architecture Overview
- Infrastructure: AWS EC2 (t3.xlarge, 4 vCPU, 16GB RAM, 30GB EBS).


- Vector Database: Qdrant (deployed via Docker).


- Embedding Model: AWS Bedrock (amazon.titan-embed-text-v2).


- Data Processing: AWS Batch Embeddings (Parallelized).

- Frontend/API: Vue.js + FastAPI (hosted via Nginx on EC2).


- Data Source: Amazon Product Dataset (1.4 million rows) from Kaggle.
## Implementation Lifecycle
### Phase 1: Local Prototyping & Verification
The project began with a local development approach to establish proof-of-concept.
- Initial Test: I processed a subset of 10,000 rows locally to validate the schema and embedding quality.


- Batch Verification: Migrated the logic to AWS Batch Embeddings using a 10k sample. This confirmed that offloading the compute-heavy embedding generation to AWS was viable and cost-effective.


### Phase 2: Scaling to 1.4 Million Vectors
Once validated, we scaled the pipeline to the full dataset.
- Parallel Processing: The 1.4M dataset was split into 29 distinct chunks (50k rows each). These were processed in parallel using AWS Batch Embeddings, significantly reducing the total compute time compared to serial processing.


- Ingestion: The resulting vectors were stored in AWS S3, downloaded, processed, and upserted into a local Dockerized Qdrant instance.

- Bottleneck Identification: While successful, the local hardware proved insufficient for serving requests. Query latency spiked to ~5 seconds, and the database frequently crashed due to memory constraints (OOM errors) when handling the full index.


### Phase 3: Cloud Migration & Optimization
To resolve local resource limits, the infrastructure was migrated to the cloud.
- EC2 Deployment: The system was redeployed on an AWS t3.xlarge instance. This provided the necessary 16GB of RAM to hold the HNSW index in memory.


- Latency Challenges: Initial SSH-based testing from a remote location (India) showed latencies of 650–700ms, primarily due to network round-trip time (RTT) rather than database performance.

- Scalar Quantization: To optimize memory usage and search speed, we applied int8 scalar quantization. This compressed vectors by 4x, reduced memory pressure, and improved raw search speeds by ~100ms.
### Phase 4: Real-World Simulation & Final Deployment
- Live Data Injection: We attempted to scrape live data (10–15k items) from major e-commerce sites to simulate real-time updates. Due to aggressive anti-bot security and time constraints, we pivoted to generating high-fidelity synthetic data using the Kimi K2 Thinking model via AWS Bedrock. This successfully demonstrated the pipeline's ability to handle new "live" data upserts and immediate retrieval.


- Production Speed Test: To eliminate network lag from the benchmarks, a lightweight FastAPI backend and Vue.js frontend were deployed directly on the EC2 instance (hosted via Nginx at demo.pradholla.com).


- Final Metrics: With the application running on the same network fabric as the database, search latency stabilized at consistently below 10ms.


### Key Takeaways & Strategic Insights
1. Cloud-First Development:
 Developing locally with 1.4M vectors created significant hardware bottlenecks that cost development time. Starting the project directly on an EC2 instance would have streamlined the workflow, justifying the marginal cloud cost against the hours saved in debugging local resource crashes.

2. Cost-Efficiency of AWS Batch:
 The cost to embed 1.4 million rows including multiple experimental runs and full dataset processing was approximately $4.00 USD. Given the massive convenience of parallelizing 29 chunks and avoiding local GPU setup, AWS Batch Embeddings proved to be an exceptionally high-value service for this scale of data.

3. Model Selection Trade-offs:
 While a local embedding model (e.g., via ONNX or sentence-transformers) might offer lower theoretical latency by removing API hops, AWS Bedrock provided superior convenience, scalability, and integration ease. For this project phase, the trade-off heavily favored the managed service approach.
 
4. Scalability of the Pipeline:
 The architecture is proven to be horizontally scalable. Adding new data, whether synthetic or scraped follows the exact same Embed -> Upsert logic verified in Phase 4. The current t3.xlarge instance with quantization has headroom to grow beyond 3 million vectors before requiring vertical scaling.