import { PermissionFlagsBits, SlashCommandBuilder } from 'discord.js';

export const commands = [
  new SlashCommandBuilder()
    .setName('quant')
    .setDescription('Request an EXL3 quantization (an admin approves it)')
    .addStringOption((opt) =>
      opt
        .setName('url')
        .setDescription('HuggingFace model URL or ID (e.g. meta-llama/Llama-3.1-8B-Instruct)')
        .setRequired(true)
    )
    .addStringOption((opt) =>
      opt
        .setName('bpw')
        .setDescription('Bits per weight, comma-separated (e.g. 3.0,4.0,5.0), or low / mid / high / ladder')
        .setRequired(true)
        .setAutocomplete(true)
    )
    .addStringOption((opt) =>
      opt
        .setName('provider')
        .setDescription('Compute provider (default auto: Colab if eligible, else RunPod)')
        .setRequired(false)
        .addChoices(
          { name: 'auto: Colab if eligible, else RunPod (default)', value: 'auto' },
          { name: 'colab: Google Colab only', value: 'colab' },
          { name: 'runpod: RunPod only', value: 'runpod' }
        )
    )
    .addStringOption((opt) =>
      opt
        .setName('prompt')
        .setDescription('Optional: a test prompt run on each finished quant; the reply shows in the result')
        .setRequired(false)
    )
    .addBooleanOption((opt) =>
      opt
        .setName('sc')
        .setDescription('Self-calibrated: measure this model and convert from a per-tensor recipe (requires head_bits)')
        .setRequired(false)
    )
    .addStringOption((opt) =>
      opt
        .setName('sc_mode')
        .setDescription('How much self-calibration to do. Implies sc. Default full')
        .setRequired(false)
        .addChoices(
          { name: 'full: measure every tensor, per-tensor recipe', value: 'full' },
          { name: 'trace: own-output calibration + -hq 2, no measure (big models)', value: 'trace' }
        )
    )
    .addStringOption((opt) =>
      opt
        .setName('subfolder')
        .setDescription('Subdirectory holding the model, for repos that ship several formats (e.g. BF16)')
        .setRequired(false)
    )
    .addIntegerOption((opt) =>
      opt
        .setName('gpu_count')
        .setDescription('GPUs on the instance (RunPod only for >1). Default 1.')
        .setRequired(false)
        .setMinValue(1)
        .setMaxValue(4)
    )
    .addIntegerOption((opt) =>
      opt
        .setName('vision_bits')
        .setDescription('Bits for the vision tower (1-8, or 16 to copy unquantized). Default depends on arch.')
        .setRequired(false)
        .setMinValue(1)
        .setMaxValue(16)
    )
    .addIntegerOption((opt) =>
      opt
        .setName('head_bits')
        .setDescription('Bits for the output head (1-8, or 16 unquantized). Required when sc is enabled; default 6 otherwise')
        .setRequired(false)
        .setMinValue(1)
        .setMaxValue(16)
    )
    .addStringOption((opt) =>
      opt
        .setName('codebook')
        .setDescription('EXL3 trellis codebook (default auto)')
        .setRequired(false)
        .addChoices(
          { name: 'auto: mul1 for dense, mcg for MoE (default)', value: 'auto' },
          { name: 'mul1', value: 'mul1' },
          { name: 'mcg', value: 'mcg' },
          { name: '3inst', value: '3inst' }
        )
    )
    .addNumberOption((opt) =>
      opt
        .setName('mtp_bits')
        .setDescription('Bits for the MTP head: 1-8, 1.5/2.5/3.5, or 16. Default 4. Ignored without one')
        .setRequired(false)
        .setMinValue(1)
        .setMaxValue(16)
    )
    .addIntegerOption((opt) =>
      opt
        .setName('ngram_bits')
        .setDescription('Bits for n-gram embedding tables. Default: bpw rounded')
        .setRequired(false)
        .setMinValue(1)
        .setMaxValue(8)
    )
    .addStringOption((opt) =>
      opt
        .setName('draft_model')
        .setDescription('A drafter (e.g. a DFlash2 repo) to quantize at 4bpw beside the model')
        .setRequired(false)
    )
    .addIntegerOption((opt) =>
      opt
        .setName('hq')
        .setDescription('Promote select layers N times (MoE mostly). Default 0, or 2 with sc_mode:trace')
        .setRequired(false)
        .setMinValue(0)
        .setMaxValue(4)
    ),

  new SlashCommandBuilder()
    .setName('catbench')
    .setDescription('Ask a model for a cute kitten twice, and look at what comes out')
    .addStringOption((opt) =>
      opt
        .setName('model')
        .setDescription('A benched model, or a HuggingFace ID to run. Leave empty to list what is benched.')
        .setRequired(false)
        .setAutocomplete(true)
    )
    .addBooleanOption((opt) =>
      opt
        .setName('refresh')
        .setDescription('(Admin) Ignore the stored result and bench it again on a fresh runtime')
        .setRequired(false)
    )
    .addStringOption((opt) =>
      opt
        .setName('revision')
        .setDescription('Branch to bench, e.g. 4.00bpw. For repos that keep one quant per branch.')
        .setRequired(false)
    )
    .addBooleanOption((opt) =>
      opt
        .setName('contribute')
        .setDescription('(Admin) Offer this result to the upstream CatBench gallery')
        .setRequired(false)
    )
    .addStringOption((opt) =>
      opt
        .setName('provider')
        .setDescription('Compute provider (default auto: Colab if eligible, else RunPod)')
        .setRequired(false)
        .addChoices(
          { name: 'auto: Colab if eligible, else RunPod (default)', value: 'auto' },
          { name: 'colab: Google Colab only', value: 'colab' },
          { name: 'runpod: RunPod only', value: 'runpod' }
        )
    ),

  new SlashCommandBuilder()
    .setName('stop')
    .setDescription('Stop a running job and terminate its compute instance')
    .addStringOption((opt) =>
      opt
        .setName('job')
        .setDescription('Active job to stop. Leave empty to stop your own running job.')
        .setRequired(false)
        .setAutocomplete(true)
    ),

  new SlashCommandBuilder()
    .setName('config')
    .setDescription('(Admin) Bot settings')
    .setDefaultMemberPermissions(PermissionFlagsBits.Administrator)
    .addSubcommand((sub) =>
      sub
        .setName('show')
        .setDescription('Show current bot settings and provider status')
    )
    .addSubcommand((sub) =>
      sub
        .setName('quanter-role')
        .setDescription('Role whose members run /quant without approval')
        .addRoleOption((opt) =>
          opt
            .setName('role')
            .setDescription('The role. Leave empty to clear it and require approval from everyone.')
            .setRequired(false)
        )
    ),

  new SlashCommandBuilder()
    .setName('quants')
    .setDescription("Every EXL3 quant of a model on Hugging Face, ours and the community's")
    .addStringOption((opt) =>
      opt
        .setName('model')
        .setDescription("HuggingFace URL or ID. Leave empty for the bot's latest quants.")
        .setRequired(false)
    ),

  new SlashCommandBuilder().setName('queue').setDescription('Check the quantization queue status'),
  new SlashCommandBuilder().setName('health').setDescription('Check bot and control plane health summary'),

  new SlashCommandBuilder()
    .setName('history')
    .setDescription('Show recent quantization and CatBench jobs')
    .addStringOption((opt) =>
      opt
        .setName('model')
        .setDescription('Filter by model ID or substring')
        .setRequired(false)
    )
    .addUserOption((opt) =>
      opt
        .setName('user')
        .setDescription('Filter by requester')
        .setRequired(false)
    )
    .addStringOption((opt) =>
      opt
        .setName('status')
        .setDescription('Filter by final status')
        .setRequired(false)
        .addChoices(
          { name: 'completed', value: 'completed' },
          { name: 'failed', value: 'failed' },
          { name: 'stopped', value: 'stopped' },
          { name: 'rejected', value: 'rejected' },
          { name: 'cancelled', value: 'cancelled' },
          { name: 'interrupted', value: 'interrupted' }
        )
    ),

  new SlashCommandBuilder()
    .setName('pause')
    .setDescription('(Admin) Pause the job queue')
    .setDefaultMemberPermissions(PermissionFlagsBits.Administrator),

  new SlashCommandBuilder()
    .setName('resume')
    .setDescription('(Admin) Resume the job queue')
    .setDefaultMemberPermissions(PermissionFlagsBits.Administrator),

  new SlashCommandBuilder()
    .setName('diag')
    .setDescription('(Admin) Detailed diagnostics')
    .setDefaultMemberPermissions(PermissionFlagsBits.Administrator),
];
