---
title: Keyterm Prompting
---
# Keyterm Prompting

> Improve recognition of important terms with Nova-3.

Keyterm prompting lets you boost recall of product names, jargon and proper nouns on Nova-3 and Flux.
Pass up to 100 keyterms with the `keyterm` query parameter.

## Keyterms vs Keywords

The older `keywords` parameter with intensifier boost numbers (for example `keywords=acme:2`) works only
with Nova-2 and older models. On Nova-3, use `keyterm` instead; boost values are not needed.

## Usage

```bash
# Example request
curl "https://api.deepgram.com/v1/listen?model=nova-3&keyterm=Acme&keyterm=Widget"
```

### Streaming

Keyterms work for both pre-recorded and streaming requests.
