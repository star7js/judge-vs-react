// Run from the local model directory after rendering the standard pit frames.
import {AutoProcessor, Idefics3ForConditionalGeneration, RawImage, env} from '@huggingface/transformers'
env.allowRemoteModels = false
const model = await Idefics3ForConditionalGeneration.from_pretrained(process.cwd(), {
    dtype: 'q8', session_options: {intraOpNumThreads: 3, interOpNumThreads: 1}
})
const processor = await AutoProcessor.from_pretrained(process.cwd())
processor.image_processor.size = {longest_edge: 512}
processor.image_processor.do_image_splitting = false
const token = word => {
    const ids = processor.tokenizer.encode(' ' + word, {add_special_tokens: false})
    if (ids.length !== 1) throw Error('Expected one token for ' + word)
    return ids[0]
}
const jump = token('jump'), wait = token('wait')
const task = 'You walk forward 0.07 tiles per frame toward a black pit in a gray checkered floor. Two consecutive jump answers trigger one jump. '
const cue = 'Answer jump if black touches the bottom edge of the image. Otherwise answer wait.'
const anticipate = 'Anticipate the delay. Answer jump early enough that black will touch the bottom edge when the jump executes. Otherwise answer wait.'
const conditions = [['A', null], ['B', 0], ['B', 18], ['C', 0], ['C', 18]]
// All prompts for a tick see identical pixels. Only reuse vision features.
const encode = model.encode_image.bind(model)
let features
model.encode_image = async inputs => features ??= await encode(inputs)
for (let tick = 0; tick < 108; ++tick) {
    features = undefined
    const image = await RawImage.read('frames/' + tick + '.png')
    for (const [arm, stated] of conditions) {
        const delay = stated === null ? '' : 'Execution delay is ' + stated + ' frames after triggering. '
        const text = task + delay + (arm === 'C' ? anticipate : cue) + ' Answer with one word.'
        const prompt = processor.apply_chat_template([
            {role:'user', content:[{type:'image'}, {type:'text', text}]}
        ], {add_generation_prompt:true})
        const inputs = await processor(prompt, image)
        const {logits} = await model(inputs)
        const offset = logits.data.length - logits.dims.at(-1)
        const margin = logits.data[offset+jump] - logits.data[offset+wait]
        if (!Number.isFinite(margin)) throw Error('Invalid logits')
        console.log(JSON.stringify({tick, arm, stated, margin}))
    }
}
