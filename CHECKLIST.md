# Project Checklist

Use this checklist to ensure your Multi-Source RAG system is properly set up.

## ✅ Pre-deployment Checklist

### Google Cloud Setup
- [ ] GCP project created and billing enabled
- [ ] gcloud CLI installed and configured
- [ ] Authenticated with `gcloud auth login`
- [ ] Set default project: `gcloud config set project cognel`

### APIs Enabled
- [ ] Vertex AI API (`aiplatform.googleapis.com`)
- [ ] Firestore API (`firestore.googleapis.com`)
- [ ] Cloud Storage API (`storage-api.googleapis.com`)
- [ ] Cloud Run API (`run.googleapis.com`)
- [ ] Cloud Build API (`cloudbuild.googleapis.com`)

### Resources Created
- [ ] Firestore database created (`multisource-rag`)
- [ ] GCS bucket created (`cognel-rag-bucket`)
- [ ] Vertex AI Vector Search index created
- [ ] Vector Search index endpoint created and deployed
- [ ] IAM permissions configured

### Local Setup
- [ ] Python 3.11+ installed
- [ ] Virtual environment created
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] `.env` file created and configured
- [ ] Firestore initialized (`python scripts/init_firestore.py`)

## ✅ Testing Checklist

### Unit Tests
- [ ] All modules import successfully
- [ ] Text chunking works correctly
- [ ] Text cleaning functions properly
- [ ] Metadata extraction works

### Integration Tests
- [ ] Can connect to Firestore
- [ ] Can upload to GCS
- [ ] Can generate embeddings with Vertex AI
- [ ] Can query Gemini API
- [ ] Can perform vector search

### End-to-End Tests
- [ ] PDF upload and processing works
- [ ] Web scraping works
- [ ] CSV upload works
- [ ] Query and retrieval works
- [ ] Answer generation with citations works
- [ ] Streamlit app launches successfully

## ✅ Deployment Checklist

### Pre-deployment
- [ ] All tests passing
- [ ] Environment variables configured
- [ ] Dockerfile builds successfully
- [ ] No sensitive data in code
- [ ] `.gitignore` configured properly

### Cloud Run Deployment
- [ ] Cloud Build API enabled
- [ ] Service account permissions set
- [ ] Region configured correctly
- [ ] Memory and CPU limits set appropriately
- [ ] Timeout configured (300s recommended)
- [ ] Environment variables passed correctly

### Post-deployment
- [ ] Cloud Run service accessible
- [ ] Streamlit app loads in browser
- [ ] Can upload documents
- [ ] Can ask questions and get answers
- [ ] Monitoring enabled
- [ ] Budget alerts configured

## ✅ Security Checklist

### Authentication & Authorization
- [ ] Application Default Credentials configured
- [ ] Service account uses principle of least privilege
- [ ] No API keys in code or version control
- [ ] `.env` file in `.gitignore`
- [ ] Production uses service account (not user credentials)

### Data Protection
- [ ] Firestore security rules configured
- [ ] GCS bucket permissions set correctly
- [ ] No public access to sensitive data
- [ ] Encryption at rest enabled (default in GCP)
- [ ] Encryption in transit enabled (HTTPS)

### Production Security
- [ ] Authentication added to Streamlit app
- [ ] CORS configured properly
- [ ] Rate limiting implemented
- [ ] Input validation enabled
- [ ] Error messages don't leak sensitive info

## ✅ Performance Checklist

### Optimization
- [ ] Chunk size optimized (512 chars recommended)
- [ ] Embedding batch size configured
- [ ] Vector search K optimized
- [ ] Re-ranking top-K set appropriately
- [ ] Caching enabled where appropriate

### Monitoring
- [ ] Cloud Monitoring dashboards created
- [ ] Logging configured and working
- [ ] Error tracking enabled
- [ ] Performance metrics tracked
- [ ] Cost monitoring enabled

## ✅ Documentation Checklist

### Code Documentation
- [ ] All modules have docstrings
- [ ] Complex functions documented
- [ ] README.md complete
- [ ] SETUP.md available
- [ ] QUICKSTART.md available
- [ ] ARCHITECTURE.md available

### User Documentation
- [ ] Usage examples provided
- [ ] API documentation available
- [ ] Troubleshooting guide included
- [ ] FAQ section created
- [ ] Video tutorial (optional)

## ✅ Maintenance Checklist

### Regular Tasks
- [ ] Monitor API usage and costs
- [ ] Review Cloud Run logs weekly
- [ ] Check Firestore storage monthly
- [ ] Update dependencies quarterly
- [ ] Review and rotate service account keys
- [ ] Backup critical data

### Updates
- [ ] Keep dependencies up to date
- [ ] Monitor for security patches
- [ ] Test new Vertex AI models
- [ ] Optimize based on usage patterns
- [ ] Gather user feedback

## ✅ Production Readiness

### Final Checks
- [ ] Load testing completed
- [ ] Disaster recovery plan documented
- [ ] Backup and restore tested
- [ ] Monitoring and alerting configured
- [ ] Team trained on system
- [ ] Support process defined
- [ ] Scaling plan documented
- [ ] Cost optimization reviewed

## Troubleshooting Quick Reference

### Common Issues

**"Authentication failed"**
```bash
gcloud auth application-default login
```

**"Firestore permission denied"**
```bash
gcloud projects add-iam-policy-binding cognel \
    --member="user:YOUR_EMAIL" \
    --role="roles/datastore.user"
```

**"Vector search endpoint not found"**
- Verify INDEX_ID and ENDPOINT_ID in `.env`
- Check endpoint status in Vertex AI console

**"Module not found"**
```bash
pip install -r requirements.txt --upgrade
```

**"Out of memory"**
- Increase Cloud Run memory limit
- Reduce batch sizes in code
- Optimize chunk sizes

## Support

- **Documentation**: Check README.md, SETUP.md, QUICKSTART.md
- **Issues**: Review Cloud Logging in GCP Console
- **Community**: Stack Overflow with tag `vertex-ai`
- **GCP Support**: Google Cloud support portal

---

Last Updated: December 2025
